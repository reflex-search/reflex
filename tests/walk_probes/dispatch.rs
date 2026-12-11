//! Dispatch: `Shape` is an interface (or base type) that `Alpha` and `Beta` implement,
//! each with its own `draw`; the target is `Alpha`'s `draw`. `paint(s: Shape)` calls
//! `s.draw()`, and two tests call `paint`: one with an `Alpha`, one with a `Beta`. The
//! call through `Shape` runs the target only for an `Alpha`, so the walk must keep the
//! `Alpha` test and leave the `Beta` test out, in `unset` with a need that names `Alpha`.
//! Without the construct both tests are listed. Rust lists only the `Alpha` test, but
//! through its trait-impl hop (`via Alpha`), not through `paint`.

use super::{Probe, function, test_names};
use reflex::models::Language;
use serde_json::Value;

/// A test name in lower case, letters and digits only (`TestDrawsAlpha` → `testdrawsalpha`).
fn plain(name: &str) -> String {
    name.chars()
        .filter(char::is_ascii_alphanumeric)
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

fn shows(walk: &Value) -> Result<(), String> {
    if ["paint", "Paint"]
        .iter()
        .all(|n| function(walk, n).is_none())
    {
        return Err("the walk does not reach paint, the call through Shape".into());
    }
    let names: Vec<String> = test_names(walk).iter().map(|n| plain(n)).collect();
    if !names.iter().any(|n| n.contains("drawsalpha")) {
        return Err(format!(
            "the walk does not list the Alpha test: tests {names:?}"
        ));
    }
    if names.iter().any(|n| n.contains("drawsbeta")) {
        return Err(format!(
            "the walk lists the Beta test, which never makes an Alpha: tests {names:?}"
        ));
    }
    let needs: Vec<&str> = walk["unset"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| r["needs"].as_str())
        .collect();
    if !needs.iter().any(|n| n.contains("Alpha")) {
        return Err(format!("no `unset` row needs Alpha: needs {needs:?}"));
    }
    Ok(())
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        Language::Rust => (
            vec![
                ("src/lib.rs", "pub mod a;\n"),
                (
                    "src/a.rs",
                    "pub trait Shape { fn draw(&self) -> u32; }\n\
                     pub struct Alpha;\n\
                     pub struct Beta;\n\
                     impl Shape for Alpha {\n\
                     \x20   fn draw(&self) -> u32 { 1 }\n\
                     }\n\
                     impl Shape for Beta {\n\
                     \x20   fn draw(&self) -> u32 { 2 }\n\
                     }\n\
                     pub fn paint(s: &dyn Shape) -> u32 { s.draw() }\n\
                     #[cfg(test)]\n\
                     mod tests {\n\
                     \x20   use super::*;\n\
                     \x20   #[test]\n\
                     \x20   fn draws_alpha() { paint(&Alpha); }\n\
                     \x20   #[test]\n\
                     \x20   fn draws_beta() { paint(&Beta); }\n\
                     }\n",
                ),
            ],
            "draw",
            ("src/a.rs", "fn draw(&self) -> u32 { 1 }"),
        ),
        Language::Go => (
            vec![
                (
                    "a.go",
                    "package p\n\n\
                     type Shape interface{ Draw() int }\n\n\
                     type Alpha struct{}\n\n\
                     type Beta struct{}\n\n\
                     func (Alpha) Draw() int { return 1 }\n\n\
                     func (Beta) Draw() int { return 2 }\n\n\
                     func Paint(s Shape) int { return s.Draw() }\n",
                ),
                (
                    "a_test.go",
                    "package p\n\n\
                     import \"testing\"\n\n\
                     func TestDrawsAlpha(t *testing.T) { Paint(Alpha{}) }\n\n\
                     func TestDrawsBeta(t *testing.T) { Paint(Beta{}) }\n",
                ),
            ],
            "Draw",
            ("a.go", "func (Alpha) Draw"),
        ),
        Language::TypeScript => (
            vec![
                (
                    "a.ts",
                    "export interface Shape { draw(): number }\n\
                     export class Alpha implements Shape {\n\
                     \x20 draw(): number { return 1; }\n\
                     }\n\
                     export class Beta implements Shape {\n\
                     \x20 draw(): number { return 2; }\n\
                     }\n\
                     export function paint(s: Shape): number { return s.draw(); }\n",
                ),
                (
                    "a.test.ts",
                    "import { Alpha, Beta, paint } from \"./a\";\n\
                     it(\"draws alpha\", () => { paint(new Alpha()); });\n\
                     it(\"draws beta\", () => { paint(new Beta()); });\n",
                ),
            ],
            "draw",
            ("a.ts", "return 1;"),
        ),
        Language::JavaScript => (
            vec![
                (
                    "a.js",
                    "export class Shape {\n\
                     \x20 draw() { return 0; }\n\
                     }\n\
                     export class Alpha extends Shape {\n\
                     \x20 draw() { return 1; }\n\
                     }\n\
                     export class Beta extends Shape {\n\
                     \x20 draw() { return 2; }\n\
                     }\n\
                     export function paint(s) { return s.draw(); }\n",
                ),
                (
                    "a.test.js",
                    "import { Alpha, Beta, paint } from \"./a\";\n\
                     it(\"draws alpha\", () => { paint(new Alpha()); });\n\
                     it(\"draws beta\", () => { paint(new Beta()); });\n",
                ),
            ],
            "draw",
            ("a.js", "return 1;"),
        ),
        Language::Python => (
            vec![
                (
                    "a.py",
                    "class Shape:\n\
                     \x20   def draw(self): return 0\n\n\n\
                     class Alpha(Shape):\n\
                     \x20   def draw(self): return 1\n\n\n\
                     class Beta(Shape):\n\
                     \x20   def draw(self): return 2\n\n\n\
                     def paint(s: Shape):\n\
                     \x20   return s.draw()\n",
                ),
                (
                    "test_a.py",
                    "from a import Alpha, Beta, paint\n\n\n\
                     def test_draws_alpha():\n\
                     \x20   paint(Alpha())\n\n\n\
                     def test_draws_beta():\n\
                     \x20   paint(Beta())\n",
                ),
            ],
            "draw",
            ("a.py", "return 1"),
        ),
        Language::Java => (
            vec![
                (
                    "src/main/java/p/Canvas.java",
                    "package p;\n\n\
                     interface Shape { int draw(); }\n\n\
                     class Alpha implements Shape {\n\
                     \x20   public int draw() { return 1; }\n\
                     }\n\n\
                     class Beta implements Shape {\n\
                     \x20   public int draw() { return 2; }\n\
                     }\n\n\
                     public class Canvas {\n\
                     \x20   public static int paint(Shape s) { return s.draw(); }\n\
                     }\n",
                ),
                (
                    "src/test/java/p/CanvasTest.java",
                    "package p;\n\n\
                     import org.junit.jupiter.api.Test;\n\n\
                     class CanvasTest {\n\
                     \x20   @Test\n\
                     \x20   void drawsAlpha() { Canvas.paint(new Alpha()); }\n\n\
                     \x20   @Test\n\
                     \x20   void drawsBeta() { Canvas.paint(new Beta()); }\n\
                     }\n",
                ),
            ],
            "draw",
            ("src/main/java/p/Canvas.java", "return 1;"),
        ),
        Language::Kotlin => (
            vec![
                (
                    "src/main/kotlin/p/Canvas.kt",
                    "package p\n\n\
                     interface Shape { fun draw(): Int }\n\n\
                     class Alpha : Shape {\n\
                     \x20   override fun draw(): Int = 1\n\
                     }\n\n\
                     class Beta : Shape {\n\
                     \x20   override fun draw(): Int = 2\n\
                     }\n\n\
                     fun paint(s: Shape): Int = s.draw()\n",
                ),
                (
                    "src/test/kotlin/p/CanvasTest.kt",
                    "package p\n\n\
                     import org.junit.jupiter.api.Test\n\n\
                     class CanvasTest {\n\
                     \x20   @Test\n\
                     \x20   fun drawsAlpha() { paint(Alpha()) }\n\n\
                     \x20   @Test\n\
                     \x20   fun drawsBeta() { paint(Beta()) }\n\
                     }\n",
                ),
            ],
            "draw",
            ("src/main/kotlin/p/Canvas.kt", "Int = 1"),
        ),
        Language::CSharp => (
            vec![
                ("src/P.csproj", "<Project />\n"),
                (
                    "src/Canvas.cs",
                    "namespace P\n{\n\
                     \x20   public interface IShape { int Draw(); }\n\n\
                     \x20   public class Alpha : IShape\n\
                     \x20   {\n\
                     \x20       public int Draw() { return 1; }\n\
                     \x20   }\n\n\
                     \x20   public class Beta : IShape\n\
                     \x20   {\n\
                     \x20       public int Draw() { return 2; }\n\
                     \x20   }\n\n\
                     \x20   public static class Canvas\n\
                     \x20   {\n\
                     \x20       public static int Paint(IShape s) { return s.Draw(); }\n\
                     \x20   }\n\
                     }\n",
                ),
                (
                    "tests/CanvasTest.cs",
                    "using Xunit;\n\n\
                     namespace P\n{\n\
                     \x20   public class CanvasTest\n\
                     \x20   {\n\
                     \x20       [Fact]\n\
                     \x20       public void DrawsAlpha() { Canvas.Paint(new Alpha()); }\n\n\
                     \x20       [Fact]\n\
                     \x20       public void DrawsBeta() { Canvas.Paint(new Beta()); }\n\
                     \x20   }\n\
                     }\n",
                ),
            ],
            "Draw",
            ("src/Canvas.cs", "return 1;"),
        ),
        Language::PHP => (
            vec![
                (
                    "src/Canvas.php",
                    "<?php\n\n\
                     namespace P;\n\n\
                     interface Shape { public function draw(): int; }\n\n\
                     class Alpha implements Shape\n{\n\
                     \x20   public function draw(): int { return 1; }\n\
                     }\n\n\
                     class Beta implements Shape\n{\n\
                     \x20   public function draw(): int { return 2; }\n\
                     }\n\n\
                     class Canvas\n{\n\
                     \x20   public static function paint(Shape $s): int { return $s->draw(); }\n\
                     }\n",
                ),
                (
                    "tests/CanvasTest.php",
                    "<?php\n\n\
                     use P\\Alpha;\n\
                     use P\\Beta;\n\
                     use P\\Canvas;\n\
                     use PHPUnit\\Framework\\TestCase;\n\n\
                     class CanvasTest extends TestCase\n{\n\
                     \x20   public function testDrawsAlpha(): void { Canvas::paint(new Alpha()); }\n\n\
                     \x20   public function testDrawsBeta(): void { Canvas::paint(new Beta()); }\n\
                     }\n",
                ),
            ],
            "draw",
            ("src/Canvas.php", "return 1;"),
        ),
        Language::Ruby => (
            vec![
                (
                    "lib/canvas.rb",
                    "class Alpha\n\
                     \x20 def draw\n\
                     \x20   1\n\
                     \x20 end\n\
                     end\n\n\
                     class Beta\n\
                     \x20 def draw\n\
                     \x20   2\n\
                     \x20 end\n\
                     end\n\n\
                     class Canvas\n\
                     \x20 def self.paint(s)\n\
                     \x20   s.draw\n\
                     \x20 end\n\
                     end\n",
                ),
                (
                    "test/test_canvas.rb",
                    "require \"minitest/autorun\"\n\n\
                     class CanvasTest < Minitest::Test\n\
                     \x20 def test_draws_alpha\n\
                     \x20   Canvas.paint(Alpha.new)\n\
                     \x20 end\n\n\
                     \x20 def test_draws_beta\n\
                     \x20   Canvas.paint(Beta.new)\n\
                     \x20 end\n\
                     end\n",
                ),
            ],
            "draw",
            ("lib/canvas.rb", "def draw"),
        ),
        Language::Cpp => (
            vec![
                (
                    "src/canvas.cpp",
                    "struct Shape { virtual int draw() = 0; };\n\n\
                     struct Alpha : Shape {\n\
                     \x20   int draw() override { return 1; }\n\
                     };\n\n\
                     struct Beta : Shape {\n\
                     \x20   int draw() override { return 2; }\n\
                     };\n\n\
                     int paint(Shape& s) { return s.draw(); }\n",
                ),
                (
                    "tests/canvas_test.cpp",
                    "#include <gtest/gtest.h>\n\n\
                     struct Shape { virtual int draw() = 0; };\n\
                     struct Alpha : Shape { int draw() override; };\n\
                     struct Beta : Shape { int draw() override; };\n\
                     int paint(Shape& s);\n\n\
                     TEST(Canvas, DrawsAlpha) {\n\
                     \x20   Alpha a;\n\
                     \x20   paint(a);\n\
                     }\n\n\
                     TEST(Canvas, DrawsBeta) {\n\
                     \x20   Beta b;\n\
                     \x20   paint(b);\n\
                     }\n",
                ),
            ],
            "draw",
            ("src/canvas.cpp", "return 1;"),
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
