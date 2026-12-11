//! Setup code: `Fast` and `Slow` implement `run` (C#, PHP: an interface; Ruby: a base
//! class whose `go` calls `run` on self), and `go` calls it through the base type, so it
//! runs `Fast.run` only on a `Fast` (`dispatch_needs`). Two test classes call `go` on a
//! runner their setup code makes (C#: a field initializer; PHP, Ruby: `setUp` / `setup`):
//! one a `Fast`, one a `Slow`. No test body names either type. The walk must keep the
//! `Fast` test and leave the `Slow` one out (`unset`): without the construct no test
//! names `Fast`, and both are left out.
//!
//! Java and Kotlin (Gap): setup code counts only against what a call through a base type
//! needs, and their `dispatch` cell is a Gap too (no needs). The same case lists both
//! tests there, which is the dispatch gap, not this one: no probe.

use super::{Probe, test_names};
use reflex::models::Language;
use serde_json::Value;

fn shows(walk: &Value) -> Result<(), String> {
    let names: Vec<String> = test_names(walk).iter().map(|n| n.to_lowercase()).collect();
    let fast = names.iter().any(|n| n.contains("fast"));
    let slow = names.iter().any(|n| n.contains("slow"));
    let unset = walk["unset"].as_array().is_some_and(|u| !u.is_empty());
    if fast && !slow && unset {
        Ok(())
    } else {
        Err(format!(
            "the walk lists the tests {names:?} (unset: {}), not only the one whose setup \
             makes a Fast",
            walk["unset"]
        ))
    }
}

pub fn probe(lang: Language) -> Option<Probe> {
    let (files, target, at): (Vec<(&'static str, &str)>, _, _) = match lang {
        Language::CSharp => (
            vec![
                (
                    "src/Runner.cs",
                    "namespace P\n{\n\
                     \x20   public interface IRunner { int Run(); }\n\n\
                     \x20   public class Fast : IRunner\n\
                     \x20   {\n\
                     \x20       public int Run() { return 1; }\n\
                     \x20   }\n\n\
                     \x20   public class Slow : IRunner\n\
                     \x20   {\n\
                     \x20       public int Run() { return 2; }\n\
                     \x20   }\n\n\
                     \x20   public static class Driver\n\
                     \x20   {\n\
                     \x20       public static int Go(IRunner r) { return r.Run(); }\n\
                     \x20   }\n\
                     }\n",
                ),
                (
                    "tests/RunnerTest.cs",
                    "using Xunit;\n\n\
                     namespace P\n{\n\
                     \x20   public class FastTest\n\
                     \x20   {\n\
                     \x20       private readonly IRunner runner = new Fast();\n\n\
                     \x20       [Fact]\n\
                     \x20       public void RunsFast() { Driver.Go(runner); }\n\
                     \x20   }\n\n\
                     \x20   public class SlowTest\n\
                     \x20   {\n\
                     \x20       private readonly IRunner runner = new Slow();\n\n\
                     \x20       [Fact]\n\
                     \x20       public void RunsSlow() { Driver.Go(runner); }\n\
                     \x20   }\n\
                     }\n",
                ),
            ],
            "Run",
            ("src/Runner.cs", "return 1;"),
        ),
        Language::PHP => (
            vec![
                (
                    "src/Runner.php",
                    "<?php\n\n\
                     namespace P;\n\n\
                     interface Runner { public function run(): int; }\n\n\
                     class Fast implements Runner\n{\n\
                     \x20   public function run(): int { return 1; }\n\
                     }\n\n\
                     class Slow implements Runner\n{\n\
                     \x20   public function run(): int { return 2; }\n\
                     }\n\n\
                     class Driver\n{\n\
                     \x20   public static function go(Runner $r): int { return $r->run(); }\n\
                     }\n",
                ),
                (
                    "tests/FastTest.php",
                    "<?php\n\n\
                     use P\\Driver;\n\
                     use P\\Fast;\n\
                     use P\\Runner;\n\
                     use PHPUnit\\Framework\\TestCase;\n\n\
                     class FastTest extends TestCase\n{\n\
                     \x20   private Runner $runner;\n\n\
                     \x20   protected function setUp(): void { $this->runner = new Fast(); }\n\n\
                     \x20   public function testRunsFast(): void { Driver::go($this->runner); }\n\
                     }\n",
                ),
                (
                    "tests/SlowTest.php",
                    "<?php\n\n\
                     use P\\Driver;\n\
                     use P\\Slow;\n\
                     use P\\Runner;\n\
                     use PHPUnit\\Framework\\TestCase;\n\n\
                     class SlowTest extends TestCase\n{\n\
                     \x20   private Runner $runner;\n\n\
                     \x20   protected function setUp(): void { $this->runner = new Slow(); }\n\n\
                     \x20   public function testRunsSlow(): void { Driver::go($this->runner); }\n\
                     }\n",
                ),
            ],
            "run",
            ("src/Runner.php", "return 1;"),
        ),
        Language::Ruby => (
            vec![
                (
                    "lib/a.rb",
                    "class Base\n\
                     \x20 def go\n\
                     \x20   run\n\
                     \x20 end\n\
                     end\n\n\
                     class Fast < Base\n\
                     \x20 def run\n\
                     \x20   1\n\
                     \x20 end\n\
                     end\n\n\
                     class Slow < Base\n\
                     \x20 def run\n\
                     \x20   2\n\
                     \x20 end\n\
                     end\n",
                ),
                (
                    "test/test_a.rb",
                    "require \"minitest/autorun\"\n\n\
                     class FastTest < Minitest::Test\n\
                     \x20 def setup\n\
                     \x20   @r = Fast.new\n\
                     \x20 end\n\n\
                     \x20 def test_runs_fast\n\
                     \x20   @r.go\n\
                     \x20 end\n\
                     end\n\n\
                     class SlowTest < Minitest::Test\n\
                     \x20 def setup\n\
                     \x20   @r = Slow.new\n\
                     \x20 end\n\n\
                     \x20 def test_runs_slow\n\
                     \x20   @r.go\n\
                     \x20 end\n\
                     end\n",
                ),
            ],
            "run",
            ("lib/a.rb", "def run"),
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
