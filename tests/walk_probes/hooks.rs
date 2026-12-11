//! Hooks: a per-test hook of a test class calls the target, and the class's two tests
//! (`first`, `second`) do not. The runner calls the hook before each test, so the walk
//! must list both tests; without the hook reading, the hook has no callers and the walk
//! lists none.

use super::{Probe, test_names};
use reflex::models::Language;
use serde_json::Value;

fn shows(walk: &Value) -> Result<(), String> {
    let names = test_names(walk);
    let has = |w: &str| names.iter().any(|n| n.to_lowercase().contains(w));
    if has("first") && has("second") {
        Ok(())
    } else {
        Err(format!(
            "the walk lists {names:?}, not both tests the hook runs for"
        ))
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        Language::Go => (
            vec![
                ("a.go", "package p\n\nfunc Leaf() int { return 1 }\n"),
                (
                    "a_test.go",
                    "package p\n\n\
                     import (\n\
                     \t\"os\"\n\
                     \t\"testing\"\n\
                     )\n\n\
                     func TestMain(m *testing.M) {\n\
                     \tLeaf()\n\
                     \tos.Exit(m.Run())\n\
                     }\n\n\
                     func TestFirst(t *testing.T) {}\n\n\
                     func TestSecond(t *testing.T) {}\n",
                ),
            ],
            "Leaf",
            ("a.go", "func Leaf"),
        ),
        Language::Python => (
            vec![
                ("a.py", "def leaf():\n    return 1\n"),
                (
                    "test_a.py",
                    "import unittest\n\n\
                     from a import leaf\n\n\n\
                     class ATest(unittest.TestCase):\n\
                     \x20   def setUp(self):\n\
                     \x20       leaf()\n\n\
                     \x20   def test_first(self):\n\
                     \x20       pass\n\n\
                     \x20   def test_second(self):\n\
                     \x20       pass\n",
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
                     }\n",
                ),
                (
                    "src/test/java/p/ATest.java",
                    "package p;\n\n\
                     import org.junit.jupiter.api.BeforeEach;\n\
                     import org.junit.jupiter.api.Test;\n\n\
                     class ATest {\n\
                     \x20   @BeforeEach\n\
                     \x20   void init() { A.leaf(); }\n\n\
                     \x20   @Test\n\
                     \x20   void first() {}\n\n\
                     \x20   @Test\n\
                     \x20   void second() {}\n\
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
                    "package p\n\nfun leaf(): Int = 1\n",
                ),
                (
                    "src/test/kotlin/p/ATest.kt",
                    "package p\n\n\
                     import org.junit.jupiter.api.BeforeEach\n\
                     import org.junit.jupiter.api.Test\n\n\
                     class ATest {\n\
                     \x20   @BeforeEach\n\
                     \x20   fun init() { leaf() }\n\n\
                     \x20   @Test\n\
                     \x20   fun first() {}\n\n\
                     \x20   @Test\n\
                     \x20   fun second() {}\n\
                     }\n",
                ),
            ],
            "leaf",
            ("src/main/kotlin/p/A.kt", "fun leaf"),
        ),
        // xUnit builds a new instance of the class for each test: its constructor is the
        // per-test hook.
        Language::CSharp => (
            vec![
                (
                    "src/A.cs",
                    "namespace P\n{\n\
                     \x20   public static class A\n\
                     \x20   {\n\
                     \x20       public static int Leaf() { return 1; }\n\
                     \x20   }\n\
                     }\n",
                ),
                (
                    "tests/ATest.cs",
                    "using Xunit;\n\n\
                     namespace P\n{\n\
                     \x20   public class ATest\n\
                     \x20   {\n\
                     \x20       public ATest() { A.Leaf(); }\n\n\
                     \x20       [Fact]\n\
                     \x20       public void First() { }\n\n\
                     \x20       [Fact]\n\
                     \x20       public void Second() { }\n\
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
                     class A\n{\n\
                     \x20   public static function leaf(): int { return 1; }\n\
                     }\n",
                ),
                (
                    "tests/ATest.php",
                    "<?php\n\n\
                     use P\\A;\n\
                     use PHPUnit\\Framework\\TestCase;\n\n\
                     class ATest extends TestCase\n{\n\
                     \x20   protected function setUp(): void { A::leaf(); }\n\n\
                     \x20   public function testFirst(): void { }\n\n\
                     \x20   public function testSecond(): void { }\n\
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
                     \x20 end\n\
                     end\n",
                ),
                (
                    "test/test_a.rb",
                    "require \"minitest/autorun\"\n\n\
                     class ATest < Minitest::Test\n\
                     \x20 def setup\n\
                     \x20   A.leaf\n\
                     \x20 end\n\n\
                     \x20 def test_first\n\
                     \x20 end\n\n\
                     \x20 def test_second\n\
                     \x20 end\n\
                     end\n",
                ),
            ],
            "leaf",
            ("lib/a.rb", "def self.leaf"),
        ),
        // Unity calls `setUp` before each test of the file.
        Language::C => (
            vec![
                ("src/a.c", "int leaf(void) { return 1; }\n"),
                (
                    "tests/test_a.c",
                    "int leaf(void);\n\n\
                     void setUp(void) { leaf(); }\n\n\
                     void tearDown(void) {}\n\n\
                     void test_first(void) {}\n\n\
                     void test_second(void) {}\n",
                ),
            ],
            "leaf",
            ("src/a.c", "int leaf"),
        ),
        Language::Cpp => (
            vec![
                ("src/a.cpp", "int leaf() { return 1; }\n"),
                (
                    "tests/a_test.cpp",
                    "#include <gtest/gtest.h>\n\n\
                     int leaf();\n\n\
                     class ATest : public ::testing::Test {\n\
                     protected:\n\
                     \x20   void SetUp() override { leaf(); }\n\
                     };\n\n\
                     TEST_F(ATest, First) {}\n\n\
                     TEST_F(ATest, Second) {}\n",
                ),
            ],
            "leaf",
            ("src/a.cpp", "int leaf"),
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

/// NUnit's `[SetUp]` and MSTest's `[TestInitialize]`, beside xUnit's constructor.
pub fn spellings(lang: Language) -> Vec<(&'static str, Probe)> {
    if lang != Language::CSharp {
        return Vec::new();
    }
    let a = "namespace P\n{\n\
             \x20   public static class A\n\
             \x20   {\n\
             \x20       public static int Leaf() { return 1; }\n\
             \x20   }\n\
             }\n";
    let nunit = "using NUnit.Framework;\n\n\
                 namespace P\n{\n\
                 \x20   public class ATest\n\
                 \x20   {\n\
                 \x20       [SetUp]\n\
                 \x20       public void Init() { A.Leaf(); }\n\n\
                 \x20       [Test]\n\
                 \x20       public void First() { }\n\n\
                 \x20       [Test]\n\
                 \x20       public void Second() { }\n\
                 \x20   }\n\
                 }\n";
    let mstest = "using Microsoft.VisualStudio.TestTools.UnitTesting;\n\n\
                  namespace P\n{\n\
                  \x20   [TestClass]\n\
                  \x20   public class ATest\n\
                  \x20   {\n\
                  \x20       [TestInitialize]\n\
                  \x20       public void Init() { A.Leaf(); }\n\n\
                  \x20       [TestMethod]\n\
                  \x20       public void First() { }\n\n\
                  \x20       [TestMethod]\n\
                  \x20       public void Second() { }\n\
                  \x20   }\n\
                  }\n";
    [("NUnit", nunit), ("MSTest", mstest)]
        .into_iter()
        .map(|(label, test)| {
            let probe = Probe {
                files: vec![
                    ("src/A.cs", a.to_string()),
                    ("tests/ATest.cs", test.to_string()),
                ],
                target: "Leaf",
                at: ("src/A.cs", "static int Leaf"),
                shows,
            };
            (label, probe)
        })
        .collect()
}
