//! Bound names: `mid(flag)` calls the target only under `if flag && verbose`, where
//! `flag` is `mid`'s parameter and `verbose` a global. 55 tests call `mid`, one calls the
//! target itself, so the walk passes `WALK_LIKELY_MIN` and lists `likely_words`: the
//! words of the guard a test can set. `verbose` must be one; `flag`, which `mid` binds,
//! must not (without the bound names it is).

use super::Probe;
use reflex::models::Language;
use serde_json::Value;

/// Tests that call `mid` (past the walk's `likely` limit of 50).
const MID_TESTS: usize = 55;

fn shows(walk: &Value) -> Result<(), String> {
    let words: Vec<String> = walk["likely_words"]
        .as_array()
        .ok_or_else(|| {
            format!(
                "no likely_words (test_count {}, likely_count {})",
                walk["test_count"], walk["likely_count"]
            )
        })?
        .iter()
        .filter_map(|w| w.as_str().map(str::to_lowercase))
        .collect();
    if !words.iter().any(|w| w == "verbose") {
        return Err(format!(
            "likely_words {words:?} lack `verbose`: the guard was not read"
        ));
    }
    if words.iter().any(|w| w == "flag") {
        return Err(format!(
            "likely_words {words:?} name `flag`, a parameter of mid"
        ));
    }
    Ok(())
}

/// `MID_TESTS` tests from `each(i)`, then `last`.
fn tests(each: impl Fn(usize) -> String, last: &str) -> String {
    let mut out: String = (0..MID_TESTS).map(each).collect();
    out.push_str(last);
    out
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, String)>, _, _) = match lang {
        Language::Rust => (
            vec![
                ("src/lib.rs", "pub mod a;\n".to_string()),
                (
                    "src/a.rs",
                    format!(
                        "pub static VERBOSE: bool = false;\n\
                         pub fn leaf() -> u32 {{ 1 }}\n\
                         pub fn mid(flag: bool) -> u32 {{\n\
                         \x20   if flag && VERBOSE {{\n\
                         \x20       return leaf();\n\
                         \x20   }}\n\
                         \x20   0\n\
                         }}\n\
                         #[cfg(test)]\n\
                         mod tests {{\n\
                         \x20   use super::*;\n\
                         {}\
                         }}\n",
                        tests(
                            |i| format!("    #[test]\n    fn t{i}() {{ mid(true); }}\n"),
                            "    #[test]\n    fn direct() { leaf(); }\n",
                        )
                    ),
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
                     var Verbose bool\n\n\
                     func Leaf() int { return 1 }\n\n\
                     func Mid(flag bool) int {\n\
                     \tif flag && Verbose {\n\
                     \t\treturn Leaf()\n\
                     \t}\n\
                     \treturn 0\n\
                     }\n"
                    .to_string(),
                ),
                (
                    "a_test.go",
                    format!(
                        "package p\n\nimport \"testing\"\n\n{}",
                        tests(
                            |i| format!("func TestT{i}(t *testing.T) {{ Mid(true) }}\n"),
                            "func TestDirect(t *testing.T) { Leaf() }\n",
                        )
                    ),
                ),
            ],
            "Leaf",
            ("a.go", "func Leaf"),
        ),
        Language::TypeScript | Language::JavaScript => {
            let ts = lang == Language::TypeScript;
            let (src, test, ty, ret) = if ts {
                ("a.ts", "a.test.ts", ": boolean", ": number")
            } else {
                ("a.js", "a.test.js", "", "")
            };
            (
                vec![
                    (
                        src,
                        format!(
                            "export let verbose = false;\n\
                             export function leaf(){ret} {{ return 1; }}\n\
                             export function mid(flag{ty}){ret} {{\n\
                             \x20 if (flag && verbose) {{\n\
                             \x20   return leaf();\n\
                             \x20 }}\n\
                             \x20 return 0;\n\
                             }}\n"
                        ),
                    ),
                    (
                        test,
                        format!(
                            "import {{ leaf, mid }} from \"./a\";\n{}",
                            tests(
                                |i| format!("it(\"t{i}\", () => {{ mid(true); }});\n"),
                                "it(\"direct\", () => { leaf(); });\n",
                            )
                        ),
                    ),
                ],
                "leaf",
                (src, "export function leaf"),
            )
        }
        Language::Python => (
            vec![
                (
                    "a.py",
                    "VERBOSE = False\n\n\n\
                     def leaf():\n\
                     \x20   return 1\n\n\n\
                     def mid(flag):\n\
                     \x20   if flag and VERBOSE:\n\
                     \x20       return leaf()\n\
                     \x20   return 0\n"
                        .to_string(),
                ),
                (
                    "test_a.py",
                    format!(
                        "from a import leaf, mid\n{}",
                        tests(
                            |i| format!("\n\ndef test_t{i}():\n    mid(True)\n"),
                            "\n\ndef test_direct():\n    leaf()\n",
                        )
                    ),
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
                     }\n\n\
                     class B {\n\
                     \x20   static boolean verbose;\n\
                     \x20   static int mid(boolean flag) {\n\
                     \x20       if (flag && verbose) {\n\
                     \x20           return A.leaf();\n\
                     \x20       }\n\
                     \x20       return 0;\n\
                     \x20   }\n\
                     }\n"
                    .to_string(),
                ),
                (
                    "src/test/java/p/ATest.java",
                    format!(
                        "package p;\n\nimport org.junit.jupiter.api.Test;\n\nclass ATest {{\n{}}}\n",
                        tests(
                            |i| format!("    @Test\n    void t{i}() {{ B.mid(true); }}\n"),
                            "    @Test\n    void direct() { A.leaf(); }\n",
                        )
                    ),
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
                     var verbose = false\n\n\
                     fun leaf(): Int = 1\n\n\
                     fun mid(flag: Boolean): Int {\n\
                     \x20   if (flag && verbose) {\n\
                     \x20       return leaf()\n\
                     \x20   }\n\
                     \x20   return 0\n\
                     }\n"
                    .to_string(),
                ),
                (
                    "src/test/kotlin/p/ATest.kt",
                    format!(
                        "package p\n\nimport org.junit.jupiter.api.Test\n\nclass ATest {{\n{}}}\n",
                        tests(
                            |i| format!("    @Test\n    fun t{i}() {{ mid(true) }}\n"),
                            "    @Test\n    fun direct() { leaf() }\n",
                        )
                    ),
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
                     \x20   public static class A\n\
                     \x20   {\n\
                     \x20       public static int Leaf() { return 1; }\n\
                     \x20   }\n\n\
                     \x20   public static class B\n\
                     \x20   {\n\
                     \x20       public static bool Verbose;\n\
                     \x20       public static int Mid(bool flag)\n\
                     \x20       {\n\
                     \x20           if (flag && Verbose)\n\
                     \x20           {\n\
                     \x20               return A.Leaf();\n\
                     \x20           }\n\
                     \x20           return 0;\n\
                     \x20       }\n\
                     \x20   }\n\
                     }\n"
                    .to_string(),
                ),
                (
                    "tests/ATest.cs",
                    format!(
                        "using Xunit;\n\nnamespace P\n{{\n    public class ATest\n    {{\n{}    }}\n}}\n",
                        tests(
                            |i| format!(
                                "        [Fact]\n        public void T{i}() {{ B.Mid(true); }}\n"
                            ),
                            "        [Fact]\n        public void Direct() { A.Leaf(); }\n",
                        )
                    ),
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
                     }\n\n\
                     class B\n{\n\
                     \x20   public static bool $verbose = false;\n\n\
                     \x20   public static function mid(bool $flag): int\n\
                     \x20   {\n\
                     \x20       if ($flag && self::$verbose) {\n\
                     \x20           return A::leaf();\n\
                     \x20       }\n\
                     \x20       return 0;\n\
                     \x20   }\n\
                     }\n"
                    .to_string(),
                ),
                (
                    "tests/ATest.php",
                    format!(
                        "<?php\n\nuse P\\A;\nuse P\\B;\nuse PHPUnit\\Framework\\TestCase;\n\n\
                         class ATest extends TestCase\n{{\n{}}}\n",
                        tests(
                            |i| format!(
                                "    public function testT{i}(): void {{ B::mid(true); }}\n"
                            ),
                            "    public function testDirect(): void { A::leaf(); }\n",
                        )
                    ),
                ),
            ],
            "leaf",
            ("src/A.php", "function leaf"),
        ),
        Language::C => (
            vec![
                (
                    "src/a.c",
                    "int verbose;\n\n\
                     int leaf(void) { return 1; }\n\n\
                     int mid(int flag) {\n\
                     \x20   if (flag && verbose) {\n\
                     \x20       return leaf();\n\
                     \x20   }\n\
                     \x20   return 0;\n\
                     }\n"
                    .to_string(),
                ),
                (
                    "tests/test_a.c",
                    format!(
                        "int leaf(void);\nint mid(int flag);\n{}",
                        tests(
                            |i| format!("\nvoid test_t{i}(void) {{ mid(1); }}\n"),
                            "\nvoid test_direct(void) { leaf(); }\n",
                        )
                    ),
                ),
            ],
            "leaf",
            ("src/a.c", "int leaf"),
        ),
        Language::Cpp => (
            vec![
                (
                    "src/a.cpp",
                    "bool verbose = false;\n\n\
                     int leaf() { return 1; }\n\n\
                     int mid(bool flag) {\n\
                     \x20   if (flag && verbose) {\n\
                     \x20       return leaf();\n\
                     \x20   }\n\
                     \x20   return 0;\n\
                     }\n"
                    .to_string(),
                ),
                (
                    "tests/a_test.cpp",
                    format!(
                        "#include <gtest/gtest.h>\n\nint leaf();\nint mid(bool flag);\n{}",
                        tests(
                            |i| format!("\nTEST(A, T{i}) {{ mid(true); }}\n"),
                            "\nTEST(A, Direct) { leaf(); }\n",
                        )
                    ),
                ),
            ],
            "leaf",
            ("src/a.cpp", "int leaf"),
        ),
        Language::Zig => (
            vec![(
                "src/a.zig",
                format!(
                    "var verbose: bool = false;\n\n\
                     pub fn leaf() u32 {{\n\
                     \x20   return 1;\n\
                     }}\n\n\
                     pub fn mid(flag: bool) u32 {{\n\
                     \x20   if (flag and verbose) {{\n\
                     \x20       return leaf();\n\
                     \x20   }}\n\
                     \x20   return 0;\n\
                     }}\n{}",
                    tests(
                        |i| format!("\ntest \"t{i}\" {{\n    _ = mid(true);\n}}\n"),
                        "\ntest \"direct\" {\n    _ = leaf();\n}\n",
                    )
                ),
            )],
            "leaf",
            ("src/a.zig", "pub fn leaf"),
        ),
        // Ruby: a gap that comes with the guards (the walk reads no Ruby guard yet).
        _ => return None,
    };
    Some(Probe {
        files,
        target,
        at,
        shows,
    })
}
