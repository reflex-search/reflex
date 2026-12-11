#!/usr/bin/env python3
"""Tests answer keys for Go, TypeScript and Python corpora, from a test run
(step 0 of .context/MULTI_LANGUAGE_PLAN.md). The Rust keys come from tests_keys.py.

The trick is the one tests_keys.py uses. Put a marker at the start of one function's
body in a scratch copy of the corpus, run the unit tests, and read which tests ran it.
So the key is "every test that runs this function", through any call chain. No arm's
own tool (Reflex, a language server, grep) writes it. The marker goes where each
language's own parser says the body starts (ml/godefs.go, ml/tsdefs.cjs, Python `ast`).

How each runner names the test that ran the marker:
- Go: `println` writes to the test's output; `go test -json -parallel 1` names the
  running test on each output line. A subtest counts as its top-level `TestX`.
- TypeScript (vitest): the marker appends the running task (`__vitest_worker__.current`:
  its file, its line with `--includeTaskLocation`, its full name) to a file.
- Python (pytest): the marker appends `PYTEST_CURRENT_TEST` to a file. A fixture's
  setup counts for its test.
- C# (xUnit 2, step 6c): an assembly-wide `BeforeAfterTestAttribute` names the running
  test (`Ns.Class#Method`) in the probe class; tests run one at a time. A test class's
  constructor (xUnit's setup) counts for the test it is built for.
- PHP (PHPUnit 13, step 6d): an extension (`ml/php/RfxProbe.php`, loaded by a
  `phpunit.rfx.xml` beside the corpus' own) names the running test (`Class::method`)
  from the start of its preparation: its `setUp` counts for it, a data set counts as
  its method. Code run by a data provider or `setUpBeforeClass` names no test.
- C (munit, step 6f): GCC builds the tests with `-finstrument-functions`; the probe
  (`ml/c/rfx_probe.c`) is linked in. munit and `main()` are built without it, so the first
  function entered at call depth 0 is the running test. One `--no-fork` run per test
  binary names every (test, function) pair; `nm -l` maps addresses to functions. The
  callers key is clang's AST (`ml/ckeys.py`): every use, resolved by linkage.
- Zig (step 6h): a copy of the corpus gets `rfx_hit(@src())` after the `{` of every
  function and test body (`ml/zig/rfx_runner.zig`, the test runner, says how); one run
  of the test binary names every (test, function) pair. The callers key is the Debug
  test binary's DWARF (`ml/zigkeys.py`): every call the compiler resolved.
- Java (JUnit 5, step 6): an auto-detected extension (`ml/RfxProbe.java`, copied into
  the key work copy's tests) puts the running test's `Class#method` in the system
  property `rfx.test` before each test (its `@BeforeEach` methods count for it); the
  marker appends it to a file. Code run in `@BeforeAll` names no test.

A test is keyed by the line of its definition: `func TestX`, the `it(`/`test(` call,
the `def test_x`, the name of a `@Test` method. A test that cannot be located drops the question, as in
tests_keys.py. Candidates follow session_bench.candidates: a name defined once in the
scope, with 5-30 whole-word occurrences in 2+ files.

  ml_keys.py tests --repos fzf hono click --per-repo 12 --out tasks/ml_tests_keys.json
"""
from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent.resolve()
KEYS_WORK = Path(os.environ.get("COMPILER_KEYS_WORK", "/scratch/cache/compiler-keys"))
MARK = "@@REFLEX_TESTS_PROBE@@"
HOT_MARKS = 2_000_000

# scope: where the probed functions live; count: where their occurrences are counted
# (the tests too, when they sit outside the scope); test: the test command.
REPOS = {
    "fzf": {"lang": "go", "scope": "src", "count": ["src"],
            "test": ["go", "test", "-count=1", "-json", "-parallel", "1", "./src/..."]},
    # gin: a second Go corpus, held out from the Go binder's rules (step 3). Its code is at
    # the module root: scope and count are ".".
    "gin": {"lang": "go", "scope": ".", "count": ["."],
            "test": ["go", "test", "-count=1", "-json", "-parallel", "1", "./..."]},
    "hono": {"lang": "ts", "scope": "src", "count": ["src"], "tsconfig": "tsconfig.spec.json",
             "test": ["node_modules/.bin/vp", "test", "--run", "--project", "main", "src"]},
    "click": {"lang": "python", "scope": "src/click", "count": ["src", "tests"],
              "test": [".venv/bin/pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly"]},
    # rich: a second Python corpus (2026-12-08), held out from every Python rule so far.
    # Its venv pins the poetry.lock versions of pygments and markdown-it-py (newer ones
    # fail 8 rendering tests).
    "rich": {"lang": "python", "scope": "rich", "count": ["rich", "tests"],
             "test": [".venv/bin/pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly"]},
    # Java (step 6). The `java11` overlays (the HTTP client) are left out of scope and count.
    "jsoup": {"lang": "java", "scope": "src/main/java", "count": ["src/main/java", "src/test/java"],
              "test": [f"{os.environ.get('MAVEN_HOME', '/scratch/cache/maven')}/bin/mvn", "-B", "-o", "-q",
                       "test", f"-Dmaven.repo.local={os.environ.get('M2_REPO', '/scratch/cache/m2')}"]},
    # Kotlin (step 6b): the JVM target only. `defs` are the common and JVM sources (the
    # JS and Wasm `actual`s never run in the JVM tests); the two Java test files are out.
    "kotlinpoet": {"lang": "kotlin", "scope": "kotlinpoet/src",
                   "defs": ["kotlinpoet/src/commonMain", "kotlinpoet/src/jvmMain"],
                   "count": ["kotlinpoet/src/commonMain", "kotlinpoet/src/jvmMain", "kotlinpoet/src/jvmTest"],
                   # A name defined up to 6 times: kotlinpoet's builders repeat names
                   # (`addModifiers` in each Builder); defined once leaves 42 candidates.
                   "max_defs": 6,
                   "test": ["./gradlew", "--console=plain", "--offline", "-q", ":kotlinpoet:jvmTest"],
                   "compile": ["./gradlew", "--console=plain", "--offline", "--rerun-tasks",
                               ":kotlinpoet:compileTestKotlinJvm"]},
    # C# (step 6c): the net10.0 target only. Names repeat (`Emit`, `Visit` overloads and
    # implementations): up to 6 definitions, as Kotlin.
    "yamldotnet": {"lang": "csharp", "scope": "YamlDotNet", "count": ["YamlDotNet", "YamlDotNet.Test"],
                   "lib": "YamlDotNet/YamlDotNet.csproj", "testproj": "YamlDotNet.Test/YamlDotNet.Test.csproj",
                   "max_defs": 6,
                   # The 2 `ConformsWithYamlSpec` theories need the yaml-test-suite submodule.
                   "test": ["test", "YamlDotNet.Test/YamlDotNet.Test.csproj", "-f", "net10.0", "-v", "q",
                            "--filter", "FullyQualifiedName!~ConformsWithYamlSpec",
                            # A marker breaks the layout rules (IDE0055, errors in this build).
                            "-p:EnforceCodeStyleInBuild=false", "-p:TreatWarningsAsErrors=false",
                            "-p:WarningsAsErrors=", "--",
                            "xUnit.ParallelizeTestCollections=false"]},
    # PHP (step 6d). Names repeat (`render`, `parse` in each renderer and parser): up to
    # 6 definitions, as Kotlin and C#.
    "commonmark": {"lang": "php", "scope": "src", "count": ["src", "tests/unit", "tests/functional"],
                   "max_defs": 6,
                   "test": ["php", "vendor/bin/phpunit", "-c", "phpunit.rfx.xml", "--no-coverage",
                            "--do-not-cache-result", "--no-progress"]},
    # Ruby (step 6e): minitest, run in one process. Names repeat (`render`, `parse` in
    # each tag): up to 6 definitions, as Kotlin, C# and PHP.
    "liquid": {"lang": "ruby", "scope": "lib", "count": ["lib", "test"], "max_defs": 6,
               "test": ["ruby", "-Ilib", "-Itest", "-e",
                        'Dir["test/{integration,unit}/**/*_test.rb"].sort.each { |f| require "./#{f}" }',
                        "--", "--seed", "1"]},
    # C (step 6f): the library in lib/, its munit tests in tests/ (two binaries). The
    # munit submodule (tests/munit) is built, not counted: the corpus has no submodules.
    # The build is KEYS_WORK/nghttp2-build (GCC: clang has no instrumentation exclude list).
    "nghttp2": {"lang": "c", "scope": "lib", "count": ["lib", "tests"], "rg": ["-g", "!tests/munit/**"],
                "cmake": ["-DENABLE_LIB_ONLY=ON", "-DBUILD_STATIC_LIBS=ON", "-DBUILD_SHARED_LIBS=OFF",
                          "-DBUILD_TESTING=ON", "-DENABLE_FAILMALLOC=ON"],
                "no_probe": ["tests/munit/", "tests/main.c", "tests/failmalloc.c", "/nix/"],
                "bins": ["tests/main", "tests/failmalloc"], "test": ["--no-fork"]},
    # C++ (step 6g): the library (db, table, util, helpers, include, port) and its gtest
    # tests (one binary, leveldb_tests, plus env_posix_test). googletest is a submodule:
    # built, not counted. benchmarks/ is not built (don't-care). Names repeat (an
    # `Iterator`'s `Valid`, `Next`, `key` in a dozen classes): up to 6 definitions.
    "leveldb": {"lang": "cpp", "scopes": ["db", "table", "util", "helpers", "include", "port"],
                "count": ["db", "table", "util", "helpers", "include", "port", "issues"],
                "rg": ["-g", "!third_party/**"], "max_defs": 6,
                "cmake": ["-DLEVELDB_BUILD_TESTS=ON", "-DLEVELDB_BUILD_BENCHMARKS=OFF"],
                "no_probe": ["third_party/", "/nix/"],
                "bins": ["leveldb_tests", "env_posix_test"], "test": ["--gtest_brief=1"]},
    # Zig (step 6h): the library in src/ (its `test` blocks sit beside the code), more
    # tests in tests/, one test binary (zigimgtest) built by `zig build`. The fixtures
    # are zigimg/test-suite (KEYS_WORK/test-suite: the tests read `../test-suite`). Names
    # repeat (each format's `formatDetect`, `readImage`): up to 6 definitions.
    "zigimg": {"lang": "zig", "scope": "src", "count": ["src", "tests", "zigimg.zig"], "max_defs": 6,
               "bin": "zigimgtest", "links": ["test-suite"],
               "runner": ("        .use_llvm = true,\n",
                          "        .use_llvm = true,\n"
                          '        .test_runner = .{ .path = b.path("rfx_runner.zig"), .mode = .simple },\n')},
}
RG_TYPE = {"go": "go", "ts": "ts", "python": "py", "java": "java", "kotlin": "kotlin", "csharp": "cs", "php": "php",
           "ruby": "ruby", "c": "c", "cpp": "cpp", "zig": "zig"}
JAVA_HOME = os.environ.get("JAVA_HOME_21", "/scratch/cache/jdk21")
GRADLE_HOME = os.environ.get("GRADLE_USER_HOME", "/scratch/cache/gradle")
KOTLIN_VERSION = "2.4.20"  # kotlinpoet 2.4.0's (gradle/libs.versions.toml)
# Ruby 3.4 (`nix build nixpkgs#ruby_3_4 -o /scratch/cache/ruby`); test gems in GEM_HOME.
RUBY_BIN = os.environ.get("RUBY_BIN", "/scratch/cache/ruby/bin")
RUBY_ENV = {**os.environ, "GEM_HOME": os.environ.get("RUBY_GEM_HOME", "/scratch/cache/ruby-gems"),
            "PATH": f"{RUBY_BIN}:" + os.environ.get("PATH", "")}
RUBY_ENV.pop("GEM_PATH", None)
JAVA_ENV = {**os.environ, "JAVA_HOME": JAVA_HOME, "GRADLE_USER_HOME": GRADLE_HOME,
            "PATH": f"{JAVA_HOME}/bin:" + os.environ.get("PATH", "")}


def java_classpath(tree: Path) -> str:
    """The test classpath (Maven's), cached next to the work copy."""
    cache = tree.parent / f"{tree.name}-cp.txt"
    if not cache.exists():
        subprocess.run([REPOS[tree.name]["test"][0], "-B", "-o", "-q", "dependency:build-classpath",
                        REPOS[tree.name]["test"][-1], f"-Dmdep.outputFile={cache}", "-Dmdep.includeScope=test"],
                       cwd=tree, env=JAVA_ENV, check=True, capture_output=True)
    return cache.read_text().strip()


def kotlin_classpath() -> str:
    """The Kotlin compiler jars (the corpus's version, from the Gradle cache) for
    ml/KtDefs.java."""
    c = Path(GRADLE_HOME) / "caches" / "modules-2" / "files-2.1"
    jars = []
    for m in (f"org.jetbrains.kotlin/kotlin-compiler-embeddable/{KOTLIN_VERSION}",
              f"org.jetbrains.kotlin/kotlin-stdlib/{KOTLIN_VERSION}",
              f"org.jetbrains.kotlin/kotlin-script-runtime/{KOTLIN_VERSION}",
              f"org.jetbrains.kotlin/kotlin-reflect/{KOTLIN_VERSION}",
              f"org.jetbrains.kotlin/kotlin-daemon-embeddable/{KOTLIN_VERSION}",
              "org.jetbrains.kotlinx/kotlinx-coroutines-core-jvm", "org.jetbrains/annotations"):
        # The plain `name-version.jar` (a Gradle sync also fetches `-all` / `-sources`).
        art = m.split("/")[1]
        found = sorted((j for j in (c / m).rglob("*.jar") if "sources" not in j.name),
                       key=lambda j: (not re.fullmatch(rf"{re.escape(art)}-[\d.]+\.jar", j.name), j.name))
        if not found:
            sys.exit(f"no {m} jar under {c}: build the corpus once with Gradle (repos.md)")
        jars.append(str(found[0]))
    return ":".join(jars)


def kt_defs(*args: str, stdin: str | None = None) -> str:
    return subprocess.run(["java", "-cp", kotlin_classpath(), str(HERE / "ml" / "KtDefs.java"), *args],
                          input=stdin, capture_output=True, text=True, check=True, env=JAVA_ENV).stdout


# The probe files of a Kotlin work copy (untracked: `clean` ignores them). The init script
# runs the JUnit 4 tests on the JUnit Platform (the vintage engine), so that a launcher
# listener (`RfxListener`) can name the running test, and lets warnings be warnings
# (kotlinpoet sets allWarningsAsErrors; the callers key reads deprecation warnings).
KT_INIT = """allprojects {
  tasks.withType(Test).configureEach { useJUnitPlatform() }
  afterEvaluate {
    tasks.matching { it.hasProperty("compilerOptions") }.configureEach {
      compilerOptions.allWarningsAsErrors.set(false)
    }
    if (configurations.findByName("jvmTestRuntimeOnly") != null) {
      dependencies {
        jvmTestImplementation "org.junit.platform:junit-platform-launcher:1.13.4"
        jvmTestRuntimeOnly "org.junit.vintage:junit-vintage-engine:5.13.4"
      }
    }
  }
}
"""
KT_EXPECT = "package rfxprobe\n\npublic expect fun rfxHit(id: String)\n"
KT_NONJVM = "package rfxprobe\n\npublic actual fun rfxHit(id: String) {}\n"
# One line per (marker, test): a hot function would write millions.
KT_JVM = """package rfxprobe

public object RfxCurrent {
  @JvmField @Volatile public var test: String? = null
}

private val seen = java.util.concurrent.ConcurrentHashMap.newKeySet<String>()

public actual fun rfxHit(id: String) {
  val t = RfxCurrent.test ?: return
  val k = id + "\\t" + t
  if (seen.add(k)) synchronized(seen) { java.io.File(MARKS).appendText(k + "\\n") }
}

private const val MARKS = %s
"""
KT_LISTENER = """package rfxprobe

import org.junit.platform.engine.support.descriptor.MethodSource
import org.junit.platform.launcher.TestExecutionListener
import org.junit.platform.launcher.TestIdentifier

public class RfxListener : TestExecutionListener {
  override fun executionStarted(id: TestIdentifier) {
    val s = id.source.orElse(null)
    if (id.isTest && s is MethodSource) RfxCurrent.test = s.className + "#" + s.methodName
  }

  override fun executionFinished(id: TestIdentifier, r: org.junit.platform.engine.TestExecutionResult) {
    if (id.isTest) RfxCurrent.test = null
  }
}
"""


def kotlin_probe_setup(tree: Path, markfile: str) -> list[str]:
    """Write the probe files; the Gradle arguments that use them."""
    src = tree / "kotlinpoet" / "src"
    files = {
        src / "commonMain" / "kotlin" / "rfxprobe" / "RfxProbe.kt": KT_EXPECT,
        src / "nonJvmMain" / "kotlin" / "rfxprobe" / "RfxProbe.kt": KT_NONJVM,
        src / "jvmMain" / "kotlin" / "rfxprobe" / "RfxProbe.kt": KT_JVM % json.dumps(markfile),
        src / "jvmTest" / "kotlin" / "rfxprobe" / "RfxListener.kt": KT_LISTENER,
        src / "jvmTest" / "resources" / "META-INF" / "services" /
        "org.junit.platform.launcher.TestExecutionListener": "rfxprobe.RfxListener\n",
        tree / "rfx-init.gradle": KT_INIT,
    }
    for f, text in files.items():
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return ["-I", str(tree / "rfx-init.gradle"), "-Pkotlin.test.infer.jvm.variant=false"]


def kotlin_edit(tree: Path, edits: dict[str, list[tuple[int, int, str]]]) -> dict[str, str]:
    """Apply (start, end, text) replacements per file, last first; the old texts."""
    old = {}
    for rel, es in edits.items():
        f = tree / rel
        t = old.setdefault(rel, f.read_text())
        for a, b, text in sorted(es, reverse=True):
            t = t[:a] + text + t[b:]
        f.write_text(t)
    return old


def kotlin_marker(t: str, d: dict, mid: str) -> tuple[int, int, str]:
    """The replacement that puts marker `mid` at the start of `d`'s body. An `= expr`
    body becomes `= rfxHit(..).let { _ -> expr }` (`_`: an outer `it` stays visible,
    and `let` keeps `this`)."""
    b = d["body"]
    call = f'rfxprobe.rfxHit("{mid}")'
    if d["expr_end"] < 0:
        assert t[b - 1] == "{", (d, t[b - 1])
        return b, b, f" {call}; "
    e = d["expr_end"]
    return b, e, f"{call}.let {{ _ -> {t[b:e]} }}"


def kotlin_batch_probe(repo: str, tree: Path, cands: list[dict]) -> dict[str, dict]:
    """The tests key of every candidate, from one test run: marker `i` is candidate i."""
    lang = "kotlin"
    texts = {d["file"]: (tree / d["file"]).read_text() for d in cands}
    edits: dict[str, list] = collections.defaultdict(list)
    for i, d in enumerate(cands):
        edits[d["file"]].append(kotlin_marker(texts[d["file"]], d, str(i)))
    out = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        markfile = os.path.join(tmp, "marks")
        extra = kotlin_probe_setup(tree, markfile)
        old = kotlin_edit(tree, edits)
        t0 = time.time()
        try:
            proc = subprocess.run([*REPOS[repo]["test"][:1], *extra, *REPOS[repo]["test"][1:]], cwd=tree,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  errors="replace", env=JAVA_ENV, timeout=1800)
        finally:
            for rel, t in old.items():
                (tree / rel).write_text(t)
        secs = round(time.time() - t0)
        marks = Path(markfile).read_text().split("\n")[:-1] if Path(markfile).exists() else []
    if proc.returncode:
        sys.exit(f"the marked test run failed:\n{proc.stdout[-4000:]}")
    reached = collections.defaultdict(set)
    for m in marks:
        i, tid = m.split("\t", 1)
        reached[int(i)].add(tid)
    cache: dict = {}
    for i, d in enumerate(cands):
        where = f"{d['file']}:{d['line']}"
        base = {"name": d["name"], "where": where, "recv": d["recv"], "lang": lang, "seconds": secs}
        if not reached[i]:
            out[where] = {**base, "skip": "no test"}
            continue
        tests, java, bad = set(), set(), None
        for tid in sorted(reached[i]):
            loc = locate(repo, tree, tid, {}, cache)
            if loc is None:
                bad = tid
                break
            (java if loc.endswith(".java") or ".java:" in loc else tests).add(loc)
        if bad:
            out[where] = {**base, "skip": "unlocated", "unlocated": bad}
            continue
        out[where] = {**base, "tests": sorted(tests), "java_tests": sorted(java),
                      "test_names": sorted(reached[i])}
    return out


def kotlin_uses(repo: str, tree: Path, cands: list[dict]) -> dict[str, list[dict]]:
    """`path:line` of each candidate -> the uses the compiler resolves to it: every
    candidate is marked `@kotlin.Deprecated("rfxkey:i")` and the main and test sources
    compile once; each deprecation warning is a use. The caller comes from KtDefs."""
    r = REPOS[repo]
    texts = {d["file"]: (tree / d["file"]).read_text() for d in cands}
    edits: dict[str, list] = collections.defaultdict(list)
    for i, d in enumerate(cands):
        k = d["fun_kw"]
        assert texts[d["file"]][k:k + 3] == "fun", d
        edits[d["file"]].append((k, k, f'@kotlin.Deprecated("rfxkey:{i}") '))
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        extra = kotlin_probe_setup(tree, os.path.join(tmp, "marks"))
        old = kotlin_edit(tree, edits)
        try:
            proc = subprocess.run([*r["compile"][:1], *extra, *r["compile"][1:]], cwd=tree,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  errors="replace", env=JAVA_ENV, timeout=1800)
        finally:
            for rel, t in old.items():
                (tree / rel).write_text(t)
    if proc.returncode:
        sys.exit(f"the marked compile failed:\n{proc.stdout[-4000:]}")
    warn = re.compile(r"^w: file://(\S+?):(\d+):(\d+) .*\brfxkey:(\d+)\b")
    hits = []
    for l in proc.stdout.splitlines():
        m = warn.match(l)
        if m:
            rel = os.path.relpath(m[1], tree.resolve())
            hits.append((rel, int(m[2]), int(m[3]), int(m[4])))
    rows = kt_defs("callers", str(tree), stdin="".join(f"{h[0]}\t{h[1]}\t{h[2]}\n" for h in hits))
    callers = {}
    for l in rows.splitlines():
        f, line, col, c = l.split("\t")
        callers[(f, int(line), int(col))] = c or None
    uses = collections.defaultdict(list)
    for rel, line, col, i in hits:
        d = cands[i]
        uses[f"{d['file']}:{d['line']}"].append({"file": rel, "line": line, "caller": callers[(rel, line, col)]})
    return dict(uses)


# ---------------------------------------------------------------------------
# C# (step 6c): Roslyn (ml/cskeys) for definitions, uses and test methods
# ---------------------------------------------------------------------------

DOTNET_ROOT = os.environ.get("DOTNET10_ROOT", "/nix/store/i1zabwrbg1w191n2kq3bilymjfnsvvsl-dotnet-sdk-10.0.403/share/dotnet")
DOTNET = f"{DOTNET_ROOT}/dotnet"
DOTNET_ENV = {**os.environ, "DOTNET_ROOT": DOTNET_ROOT, "DOTNET": DOTNET, "DOTNET_CLI_TELEMETRY_OPTOUT": "1",
              "DOTNET_NOLOGO": "1", "PATH": f"{DOTNET_ROOT}:" + os.environ.get("PATH", "")}
CSKEYS_OUT = Path(os.environ.get("CSKEYS_OUT", "/scratch/cache/cskeys"))


def cs_keys(repo: str, tree: Path, what: str) -> str:
    """ml/cskeys `what` (defs, uses, tests) on the work copy; the tool is built once."""
    dll = CSKEYS_OUT / "bin" / "Release" / "net10.0" / "CsKeys.dll"
    src = HERE / "ml" / "cskeys"
    if not dll.exists() or max(f.stat().st_mtime for f in src.iterdir()) > dll.stat().st_mtime:
        subprocess.run([DOTNET, "build", str(src), "-c", "Release", "-v", "q",
                        f"-p:BaseIntermediateOutputPath={CSKEYS_OUT}/obj/", f"-p:BaseOutputPath={CSKEYS_OUT}/bin/"],
                       env=DOTNET_ENV, check=True, capture_output=True)
    r = REPOS[repo]
    return subprocess.run([DOTNET, str(dll), what, str(tree), r["lib"], r["testproj"]], cwd=tree,
                          capture_output=True, text=True, check=True, env=DOTNET_ENV).stdout


# The probe files of a C# work copy (untracked; removed after the run). Hit() is called
# from every marked method: a hit with no running test counts for the next test when a
# test class's constructor is on the stack (xUnit builds the class, then runs Before).
CS_PROBE = r"""// <auto-generated/>
#nullable enable
public static class RfxProbe
{
    private static readonly object Gate = new object();
    private static readonly string Marks = System.Environment.GetEnvironmentVariable("RFX_MARKS") ?? "/dev/null";
    private static readonly System.Collections.Generic.HashSet<string> Seen = new System.Collections.Generic.HashSet<string>();
    private static readonly System.Collections.Generic.Dictionary<string, string> Last = new System.Collections.Generic.Dictionary<string, string>();
    private static readonly System.Collections.Generic.List<string> Pending = new System.Collections.Generic.List<string>();
    private static string? current;

    public static void Begin(string test)
    {
        lock (Gate)
        {
            current = test;
            foreach (var id in Pending)
                Write(id, test);
            Pending.Clear();
        }
    }

    public static void End()
    {
        lock (Gate)
            current = null;
    }

    public static void Hit(string id)
    {
        lock (Gate)
        {
            if (current != null)
                Write(id, current);
            else if (InTestConstructor())
                Pending.Add(id);
        }
    }

    private static void Write(string id, string test)
    {
        if (Last.TryGetValue(id, out var last) && ReferenceEquals(last, test))
            return;
        Last[id] = test;
        var k = id + "\t" + test;
        if (Seen.Add(k))
            System.IO.File.AppendAllText(Marks, k + "\n");
    }

    private static bool InTestConstructor()
    {
        foreach (var f in new System.Diagnostics.StackTrace().GetFrames())
        {
            var m = f.GetMethod();
            if (m is System.Reflection.ConstructorInfo && m.DeclaringType is { } t && IsTestClass(t))
                return true;
        }
        return false;
    }

    private static bool IsTestClass(System.Type t)
    {
        foreach (var m in t.GetMethods())
            foreach (var a in m.GetCustomAttributes(true))
                for (var at = a.GetType(); at != null; at = at.BaseType)
                    if (at.FullName == "Xunit.FactAttribute")
                        return true;
        return false;
    }
}
"""
CS_HOOK = """// <auto-generated/>
[assembly: RfxProbeHook]

[System.AttributeUsage(System.AttributeTargets.Assembly | System.AttributeTargets.Class | System.AttributeTargets.Method)]
public sealed class RfxProbeHookAttribute : Xunit.Sdk.BeforeAfterTestAttribute
{
    public override void Before(System.Reflection.MethodInfo m) => global::RfxProbe.Begin(m.DeclaringType!.FullName + "#" + m.Name);

    public override void After(System.Reflection.MethodInfo m) => global::RfxProbe.End();
}
"""


def cs_marker(t: str, d: dict, mid: str) -> tuple[int, int, str] | None:
    """The replacement that puts marker `mid` at the start of `d`'s body: after the
    block's `{`, or `=> expr;` becomes a block. None: the offsets do not fit the text."""
    call = f'global::RfxProbe.Hit("{mid}");'
    if d["body"] >= 0:
        return (d["body"], d["body"], f" {call} ") if t[d["body"] - 1:d["body"]] == "{" else None
    a, b = d["arrow"]
    e0, e1 = d["expr"]
    if t[a:a + 2] != "=>" or t[b - 1] != ";":
        return None
    expr = t[e0:e1]
    stmt = f"{expr};" if not d["value"] or expr.startswith("throw ") else f"return {expr};"
    return a, b, f"{{ {call} {stmt} }}"


def cs_batch_probe(repo: str, tree: Path, cands: list[dict]) -> dict[str, dict]:
    """The tests key of every candidate, from one test run: marker `i` is candidate i."""
    r = REPOS[repo]
    # Roslyn's offsets count CRLF as two chars and skip a BOM: read as it does.
    def read(rel):
        with open(tree / rel, encoding="utf-8-sig", newline="") as f:
            return f.read()
    texts = {d["file"]: read(d["file"]) for d in cands}
    edits: dict[str, list] = collections.defaultdict(list)
    bad = set()
    for i, d in enumerate(cands):
        e = cs_marker(texts[d["file"]], d, str(i))
        if e is None:
            bad.add(i)
        else:
            edits[d["file"]].append(e)
    probe_files = {tree / Path(r["lib"]).parent / "RfxProbe.cs": CS_PROBE,
                   tree / Path(r["testproj"]).parent / "RfxProbeHook.cs": CS_HOOK}
    out = {}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        markfile = os.path.join(tmp, "marks")
        old = {rel: (tree / rel).read_bytes() for rel in edits}
        for f, text in probe_files.items():
            f.write_text(text)
        for rel, es in edits.items():
            t = texts[rel]
            for a, b, text in sorted(es, reverse=True):
                t = t[:a] + text + t[b:]
            with open(tree / rel, "w", encoding="utf-8", newline="") as f:
                f.write(t)
        t0 = time.time()
        try:
            proc = subprocess.run([DOTNET, *r["test"]], cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", env={**DOTNET_ENV, "RFX_MARKS": markfile},
                                  timeout=1800)
        finally:
            for rel, b in old.items():
                (tree / rel).write_bytes(b)
            for f in probe_files:
                f.unlink(missing_ok=True)
        secs = round(time.time() - t0)
        marks = Path(markfile).read_text().split("\n")[:-1] if Path(markfile).exists() else []
    if proc.returncode:
        sys.exit(f"the marked test run failed:\n{proc.stdout[-4000:]}")
    reached = collections.defaultdict(set)
    for m in marks:
        i, tid = m.split("\t", 1)
        reached[int(i)].add(tid)
    tests_of = {}
    for l in cs_keys(repo, tree, "tests").splitlines():
        row = json.loads(l)
        tests_of[row["id"]] = f"{row['file']}:{row['line']}"
    for i, d in enumerate(cands):
        where = f"{d['file']}:{d['line']}"
        base = {"name": d["name"], "where": where, "recv": d["recv"], "lang": "csharp", "seconds": secs}
        if i in bad:
            out[where] = {**base, "skip": "no marker"}
            continue
        if not reached[i]:
            out[where] = {**base, "skip": "no test"}
            continue
        miss = [t for t in sorted(reached[i]) if t not in tests_of]
        if miss:
            out[where] = {**base, "skip": "unlocated", "unlocated": miss[0]}
            continue
        out[where] = {**base, "tests": sorted({tests_of[t] for t in reached[i]}),
                      "test_names": sorted(reached[i])}
    return out


RB_RUNS: dict[str, dict] = {}


def rb_batch_run(repo: str, tree: Path) -> dict:
    """One traced test run (ml/rb/rfx_probe.rb) for every candidate: {where: {tests:
    {file:line: name}, uses: [{file, line, caller}]}, "_seconds": n}. Cached per repo."""
    if repo in RB_RUNS:
        return RB_RUNS[repo]
    r = REPOS[repo]
    cands = candidates(repo, tree)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        targets, marks = os.path.join(tmp, "targets"), os.path.join(tmp, "marks")
        Path(targets).write_text("".join(f"{i}\t{d['file']}\t{d['line']}\n" for i, d in enumerate(cands)))
        # The one test that counts object allocations fails under the trace: it is left out.
        cmd = [f"{RUBY_BIN}/ruby", "-r", str(HERE / "ml" / "rb" / "rfx_probe.rb"), *r["test"][1:],
               "--exclude", "test_interrupt_avoids_object_allocations"]
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              errors="replace", timeout=1800,
                              env={**RUBY_ENV, "RFX_ROOT": str(tree), "RFX_TARGETS": targets, "RFX_MARKS": marks})
        secs = round(time.time() - t0)
        if proc.returncode:
            sys.exit(f"the traced test run failed:\n{proc.stdout[-4000:]}")
        rows = Path(marks).read_text().split("\n")[:-1]
    out = {f"{d['file']}:{d['line']}": {"tests": {}, "uses": []} for d in cands}
    for m in rows:
        kind, i, loc, extra = m.split("\t")
        d = cands[int(i)]
        o = out[f"{d['file']}:{d['line']}"]
        if kind == "T":
            o["tests"][loc] = extra
        else:
            f, line = loc.rsplit(":", 1)
            o["uses"].append({"file": f, "line": int(line), "caller": extra or None})
    out["_seconds"] = secs
    RB_RUNS[repo] = out
    return out


def rb_batch_probe(repo: str, tree: Path, cands: list[dict]) -> dict[str, dict]:
    """The tests key of every candidate, from the traced run."""
    run = rb_batch_run(repo, tree)
    out = {}
    for d in cands:
        where = f"{d['file']}:{d['line']}"
        base = {"name": d["name"], "where": where, "recv": d["recv"], "lang": "ruby", "seconds": run["_seconds"]}
        tests = run[where]["tests"]
        out[where] = ({**base, "tests": sorted(tests), "test_names": sorted(set(tests.values()))} if tests
                      else {**base, "skip": "no test"})
    return out


C_KEYS: dict[str, dict] = {}
C_RUNS: dict[str, dict] = {}


def c_build(repo: str, tree: Path) -> Path:
    """The instrumented test binaries (configured once, then `make`): the build dir."""
    r = REPOS[repo]
    b = KEYS_WORK / f"{repo}-build"
    b.mkdir(exist_ok=True)
    probe_o = b / "rfx_probe.o"
    subprocess.run(["gcc", "-c", "-O1", "-fPIC", str(HERE / "ml" / "c" / "rfx_probe.c"), "-o", str(probe_o)],
                   check=True)
    if not (b / "CMakeCache.txt").exists():
        subprocess.run(["cmake", str(tree), *r["cmake"], "-DCMAKE_C_COMPILER=gcc", "-DCMAKE_BUILD_TYPE=Debug",
                        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                        "-DCMAKE_C_FLAGS=-O0 -finstrument-functions -finstrument-functions-exclude-file-list="
                        + ",".join(r["no_probe"]), f"-DCMAKE_EXE_LINKER_FLAGS={probe_o} -ldl"],
                       cwd=b, check=True, capture_output=True)
    subprocess.run(["make", "-j16", *[Path(x).name for x in r["bins"]]], cwd=b, check=True, capture_output=True)
    return b


def c_keys(repo: str, tree: Path) -> dict:
    """ml/ckeys.py's definitions, uses and prototypes (cached in the build dir)."""
    if repo not in C_KEYS:
        b = c_build(repo, tree)
        out = b / "ckeys.json"
        if not out.exists():
            subprocess.run([sys.executable, str(HERE / "ml" / "ckeys.py"), str(b), str(tree), str(out),
                            "--exclude", "tests/munit"], check=True)
        C_KEYS[repo] = json.loads(out.read_text())
    return C_KEYS[repo]


def c_batch_run(repo: str, tree: Path) -> dict:
    """One probed run of each test binary: {where: {test where: test name}} for every
    definition a test reached, "_seconds": n. The depth-0 function is the test, or munit's
    `wrap_<test>` (a macro expanded in the test's header: GCC instruments it); any other
    stops the run (the probe's premise failed)."""
    if repo in C_RUNS:
        return C_RUNS[repo]
    r = REPOS[repo]
    b = c_build(repo, tree)
    line_of = {(d["file"], d["name"]): d["line"] for d in c_keys(repo, tree)["defs"]}
    test_file = {d["name"]: d["file"] for d in c_keys(repo, tree)["defs"]
                 if d["file"].startswith("tests/") and d["name"].startswith("test_") and not d["macro"]}
    out: dict = collections.defaultdict(dict)
    t0 = time.time()
    for rel in r["bins"]:
        exe = b / rel
        marks = b / f"marks.{exe.name}"
        marks.unlink(missing_ok=True)
        p = subprocess.run([str(exe), *r["test"]], cwd=exe.parent, capture_output=True, text=True,
                           env={**os.environ, "RFX_MARKS": str(marks)})
        if p.returncode:
            sys.exit(f"{exe} failed:\n{p.stdout[-4000:]}{p.stderr[-2000:]}")
        syms = {}
        for l in subprocess.run(["nm", "-l", "--defined-only", str(exe)], capture_output=True, text=True,
                                check=True).stdout.splitlines():
            head, _, at = l.partition("\t")
            h = head.split()
            if len(h) == 3 and h[1] in "tTwW" and at:
                f = os.path.relpath(at.rsplit(":", 1)[0], tree)
                if not f.startswith(".."):
                    syms[int(h[0], 16)] = (f, h[2])
        for l in marks.read_text().splitlines():
            kind, a, c = l.split()
            if kind != "R":
                continue
            t, f = syms.get(int(a, 16)), syms.get(int(c, 16))
            if t is not None and t[1].startswith("wrap_test_") and t[1][5:] in test_file:
                t = (test_file[t[1][5:]], t[1][5:])
            if t is None or not (t[1].startswith("test_") and t[0].startswith("tests/")):
                sys.exit(f"{exe}: depth-0 function {t or a} is no test")
            if f is not None and f in line_of and t in line_of:
                out[f"{f[0]}:{line_of[f]}"][f"{t[0]}:{line_of[t]}"] = t[1]
    out = dict(out)
    out["_seconds"] = round(time.time() - t0)
    C_RUNS[repo] = out
    return out


def c_batch_probe(repo: str, tree: Path, cands: list[dict]) -> dict[str, dict]:
    """The tests key of every candidate, from the probed runs."""
    run = c_batch_run(repo, tree)
    out = {}
    for d in cands:
        where = f"{d['file']}:{d['line']}"
        base = {"name": d["name"], "where": where, "recv": "", "lang": "c", "seconds": run["_seconds"]}
        tests = run.get(where, {})
        out[where] = ({**base, "tests": sorted(tests), "test_names": sorted(set(tests.values()))} if tests
                      else {**base, "skip": "no test"})
    return out


CPP_KEYS: dict[str, dict] = {}
CPP_RUNS: dict[str, dict] = {}


def cpp_build(repo: str, tree: Path) -> Path:
    """The instrumented test binaries (configured once, then `make`): the build dir.
    The probe (ml/cpp/rfx_probe.cc) is a gtest listener, built against the tree's
    googletest without instrumentation."""
    r = REPOS[repo]
    b = KEYS_WORK / f"{repo}-build"
    b.mkdir(exist_ok=True)
    probe_o = b / "rfx_probe.o"
    probe_src = HERE / "ml" / "cpp" / "rfx_probe.cc"
    # Built again only when its source changed (a new object relinks every test binary).
    if not probe_o.exists() or probe_o.stat().st_mtime < probe_src.stat().st_mtime:
        subprocess.run(["g++", "-std=c++17", "-c", "-O1", "-fPIC",
                        f"-I{tree}/third_party/googletest/googletest/include",
                        str(probe_src), "-o", str(probe_o)], check=True)
    if not (b / "CMakeCache.txt").exists():
        flags = "-O0 -finstrument-functions -finstrument-functions-exclude-file-list=" + ",".join(r["no_probe"])
        # The probe needs gtest, so it is linked into the test binaries only (not into
        # cmake's compiler checks): added after the project's CMakeLists.txt has run.
        inject = b / "rfx_probe.cmake"
        inject.write_text("cmake_language(DEFER CALL _rfx_probe)\nfunction(_rfx_probe)\n"
                          + "".join(f"  if(TARGET {t})\n    target_link_libraries({t} {probe_o} dl)\n  endif()\n"
                                    for t in r["bins"]) + "endfunction()\n")
        p = subprocess.run(["cmake", str(tree), *r["cmake"], "-DCMAKE_C_COMPILER=gcc", "-DCMAKE_CXX_COMPILER=g++",
                            "-DCMAKE_BUILD_TYPE=Debug", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
                            f"-DCMAKE_CXX_FLAGS={flags}", f"-DCMAKE_PROJECT_{repo}_INCLUDE={inject}"],
                           cwd=b, capture_output=True, text=True)
        if p.returncode:
            sys.exit(f"cmake failed:\n{p.stdout[-3000:]}{p.stderr[-3000:]}")
    subprocess.run(["make", "-j16", *r["bins"]], cwd=b, check=True, capture_output=True)
    return b


def cpp_keys(repo: str, tree: Path) -> dict:
    """ml/cppkeys.py's definitions, uses, dispatch sites and prototypes (cached)."""
    if repo not in CPP_KEYS:
        b = cpp_build(repo, tree)
        out = b / "cppkeys.json"
        if not out.exists():
            subprocess.run([sys.executable, str(HERE / "ml" / "cppkeys.py"), str(b), str(tree), str(out),
                            "--exclude", "third_party"], check=True)
        CPP_KEYS[repo] = json.loads(out.read_text())
    return CPP_KEYS[repo]


def cpp_batch_run(repo: str, tree: Path) -> dict:
    """One probed run of each test binary: {where: {test where: test name}} for every
    definition a test reached, "_seconds": n, "_unmapped": symbols no definition has. A
    function is known by its mangled name (GCC's and clang's agree; an instantiation is
    at its template's line)."""
    if repo in CPP_RUNS:
        return CPP_RUNS[repo]
    r = REPOS[repo]
    b = cpp_build(repo, tree)
    where_of = cpp_keys(repo, tree)["mangled"]
    # An internal-linkage function (static, anonymous namespace) is not in the
    # mangled map (its name can repeat across files): the debug info's file and line,
    # then the nearest definition at or above it in that file (≤ 3 lines).
    by_file = collections.defaultdict(list)
    for d in cpp_keys(repo, tree)["defs"]:
        by_file[d["file"]].append((d["line"], d["where"]))
    for v in by_file.values():
        v.sort()

    def at_line(loc: str) -> str | None:
        f, _, line = loc.rpartition(":")
        if not f or not line.isdigit():
            return None
        f = os.path.relpath(f, tree) if os.path.isabs(f) else f
        best = [w for l, w in by_file.get(f, []) if 0 <= int(line) - l <= 3]
        return best[-1] if best else None

    out: dict = collections.defaultdict(dict)
    unmapped = set()
    t0 = time.time()
    for rel in r["bins"]:
        exe = b / rel
        marks = b / f"marks.{exe.name}"
        # A complete run of this binary is kept: its marks are newer than the binary.
        if not (marks.exists() and marks.stat().st_mtime > exe.stat().st_mtime):
            marks.unlink(missing_ok=True)
            p = subprocess.run([str(exe), *r["test"]], cwd=b, capture_output=True, text=True,
                               env={**os.environ, "RFX_MARKS": str(marks)})
            if p.returncode:
                marks.unlink(missing_ok=True)
                sys.exit(f"{exe} failed:\n{p.stdout[-4000:]}{p.stderr[-2000:]}")
        syms, locs = {}, {}
        for l in subprocess.run(["nm", "-l", "--defined-only", str(exe)], capture_output=True, text=True,
                                check=True).stdout.splitlines():
            h, _, loc = l.partition("\t")
            h = h.split()
            if len(h) == 3 and h[1] in "tTwW":
                syms[int(h[0], 16)] = h[2]
                if loc:
                    locs[h[2]] = loc.strip()
        tests: dict[str, tuple[str, str]] = {}
        for l in marks.read_text().splitlines():
            if l.startswith("T "):
                _, n, f, line, name = l.split(" ", 4)
                tf = os.path.relpath(f, tree) if os.path.isabs(f) else f
                tests[n] = (f"{tf}:{line}", name)
                continue
            _, n, a = l.split()
            m = syms.get(int(a, 16))
            if m is None:
                continue
            w = where_of.get(m) or (at_line(locs[m]) if m in locs else None)
            if w is None:
                unmapped.add(m)
                continue
            t, name = tests[n]
            out[w][t] = name
    out = dict(out)
    out["_seconds"] = round(time.time() - t0)
    out["_unmapped"] = sorted(unmapped)
    CPP_RUNS[repo] = out
    return out


def cpp_batch_probe(repo: str, tree: Path, cands: list[dict]) -> dict[str, dict]:
    """The tests key of every candidate, from the probed runs."""
    run = cpp_batch_run(repo, tree)
    out = {}
    for d in cands:
        where = f"{d['file']}:{d['line']}"
        base = {"name": d["name"], "where": where, "recv": d["recv"], "lang": "cpp", "seconds": run["_seconds"]}
        tests = run.get(where, {})
        out[where] = ({**base, "tests": sorted(tests), "test_names": sorted(set(tests.values()))} if tests
                      else {**base, "skip": "no test"})
    return out


# Zig 0.17.1 (`nix build nixpkgs#zig -o /scratch/cache/zig-0.17`); ml/zigkeys.py
# runs in a venv with pyelftools (`python3 -m venv /scratch/cache/py-elf`).
ZIG = os.environ.get("ZIG", "/scratch/cache/zig-0.17/bin/zig")
ZIG_ENV = {**os.environ, "ZIG_GLOBAL_CACHE_DIR": os.environ.get("ZIG_GLOBAL_CACHE_DIR", "/scratch/cache/zig-cache")}
ELF_PYTHON = os.environ.get("ELF_PYTHON", "/scratch/cache/py-elf/bin/python")
ZIG_PROBE = b'if (!@inComptime()) @import("root").rfx_hit(@src());'
ZIG_KEYS: dict[str, dict] = {}
ZIG_RUNS: dict[str, dict] = {}


def zig_files(tree: Path) -> list[str]:
    return subprocess.run(["git", "ls-files", "*.zig"], cwd=tree, capture_output=True, text=True,
                          check=True).stdout.split()


def zig_build(repo: str, tree: Path) -> Path:
    """ml/zig/zigdefs and the unprobed Debug test binary (`plain/bin/`): the build dir."""
    b = KEYS_WORK / f"{repo}-build"
    b.mkdir(exist_ok=True)
    src = HERE / "ml" / "zig" / "zigdefs.zig"
    if not (b / "zigdefs").exists() or (b / "zigdefs").stat().st_mtime < src.stat().st_mtime:
        subprocess.run([ZIG, "build-exe", "-O", "ReleaseSafe", str(src)], cwd=b, check=True, env=ZIG_ENV)
    subprocess.run([ZIG, "build", "test_build_only", "-p", str(b / "plain")], cwd=tree, check=True,
                   env=ZIG_ENV, capture_output=True)
    return b


def zig_keys(repo: str, tree: Path) -> dict:
    """ml/zigkeys.py's definitions, tests, uses and code lines (cached)."""
    if repo not in ZIG_KEYS:
        b = zig_build(repo, tree)
        exe = b / "plain" / "bin" / REPOS[repo]["bin"]
        out = b / "zigkeys.json"
        tools = [exe, HERE / "ml" / "zigkeys.py", b / "zigdefs"]
        if not out.exists() or out.stat().st_mtime < max(t.stat().st_mtime for t in tools):
            subprocess.run([ELF_PYTHON, str(HERE / "ml" / "zigkeys.py"), str(b / "zigdefs"), str(exe), str(tree),
                            str(out), *zig_files(tree)], cwd=tree, check=True)
        ZIG_KEYS[repo] = json.loads(out.read_text())
    return ZIG_KEYS[repo]


def zig_test_name(token: str) -> str:
    """A `test` declaration's name as Reflex's `in` gives it: the string, unquoted."""
    return json.loads(token) if token.startswith('"') else token


def zig_batch_run(repo: str, tree: Path) -> dict:
    """One probed run of the test binary: {where: {test where: test name}} for every
    definition a test reached, "_seconds": n. The probed copy (`probe/`) is every
    tracked file with ZIG_PROBE after each body's `{` (on its line: no line moves), the
    runner ml/zig/rfx_runner.zig wired into build.zig."""
    if repo in ZIG_RUNS:
        return ZIG_RUNS[repo]
    r = REPOS[repo]
    b = zig_build(repo, tree)
    k = zig_keys(repo, tree)
    probe = b / "probe"
    marks = probe / "rfx-marks.txt"
    runner = HERE / "ml" / "zig" / "rfx_runner.zig"
    t0 = time.time()
    # A complete run is kept: its marks are newer than the keys and the runner.
    if not (marks.exists() and marks.stat().st_mtime > max((b / "zigkeys.json").stat().st_mtime,
                                                           runner.stat().st_mtime)):
        shutil.rmtree(probe, ignore_errors=True)
        edits = collections.defaultdict(list)
        for d in k["defs"]:
            if d["file"] != "build.zig" and "naked" not in d["callconv"]:
                edits[d["file"]].append(d["insert"])
        for t in k["tests"]:
            edits[t["file"]].append(t["body"] + 1)
        for f in subprocess.run(["git", "ls-files"], cwd=tree, capture_output=True, text=True,
                                check=True).stdout.split():
            if f.startswith("."):
                continue
            (probe / f).parent.mkdir(parents=True, exist_ok=True)
            src = (tree / f).read_bytes()
            for o in sorted(set(edits.get(f, [])), reverse=True):
                src = src[:o] + b" " + ZIG_PROBE + src[o:]
            (probe / f).write_bytes(src)
        shutil.copy2(runner, probe / "rfx_runner.zig")
        build = (probe / "build.zig").read_text()
        assert build.count(r["runner"][0]) == 1, "build.zig: the test step moved"
        (probe / "build.zig").write_text(build.replace(*r["runner"]))
        for name in r["links"]:
            if not (b / name).exists():
                (b / name).symlink_to(KEYS_WORK / name)
        p = subprocess.run([ZIG, "build", "test_build_only", "-p", str(b / "probe-out")], cwd=probe,
                           capture_output=True, text=True, env=ZIG_ENV)
        if p.returncode:
            sys.exit(f"probed build failed:\n{p.stderr[-4000:]}")
        p = subprocess.run([str(b / "probe-out" / "bin" / r["bin"])], cwd=probe, capture_output=True, text=True)
        if p.returncode:
            marks.unlink(missing_ok=True)
            sys.exit(f"probed run failed:\n{p.stdout[-2000:]}{p.stderr[-4000:]}")
    # A probe's line: the line of its insert offset (a test's: its body's `{`).
    line_of = {}
    for f in {d["file"] for d in k["defs"]} | {t["file"] for t in k["tests"]}:
        src = (tree / f).read_bytes()
        line_of[f] = lambda o, src=src: src.count(b"\n", 0, o) + 1
    at = collections.defaultdict(list)
    for d in k["defs"]:
        at[(d["file"], line_of[d["file"]](d["insert"]))].append(d)
    test_at = {(t["file"], line_of[t["file"]](t["body"])): t for t in k["tests"]}
    out: dict = collections.defaultdict(dict)
    test_of: dict[str, tuple[str, str]] = {}
    for l in marks.read_text().splitlines():
        if not l.startswith("H "):
            continue
        _, n, loc, fn = l.split(" ", 3)
        f, line = loc.rsplit(":", 1)
        t = test_at.get((f, int(line)))
        if t is not None and n not in test_of:
            test_of[n] = (f"{t['file']}:{t['line']}", zig_test_name(t["name"]))
            continue
        ds = at.get((f, int(line)), [])
        if len(ds) > 1:
            ds = [d for d in ds if d["name"] == fn.rsplit(".", 1)[-1]]
        if len(ds) == 1 and n in test_of:
            tw, name = test_of[n]
            out[ds[0]["where"]][tw] = name
    out = dict(out)
    out["_seconds"] = round(time.time() - t0)
    ZIG_RUNS[repo] = out
    return out


def zig_batch_probe(repo: str, tree: Path, cands: list[dict]) -> dict[str, dict]:
    """The tests key of every candidate, from the probed run."""
    run = zig_batch_run(repo, tree)
    out = {}
    for d in cands:
        where = f"{d['file']}:{d['line']}"
        base = {"name": d["name"], "where": where, "recv": d["recv"], "lang": "zig", "seconds": run["_seconds"]}
        tests = run.get(where, {})
        out[where] = ({**base, "tests": sorted(tests), "test_names": sorted(set(tests.values()))} if tests
                      else {**base, "skip": "no test"})
    return out


def zig_uses(repo: str, tree: Path) -> dict:
    """{where: {uses, dispatch, decls}} of every definition: the DWARF uses with the
    function or test around each line (`caller`); `dispatch`, a use whose line names
    no function near it; `decls`, the lines that name it in code but have no code (a
    `comptime` value, a function no test reaches): both don't-care."""
    r = REPOS[repo]
    k = zig_keys(repo, tree)
    code = {f: set(v) for f, v in k["code"].items()}
    spans = collections.defaultdict(list)
    for d in k["defs"]:
        spans[d["file"]].append((d["line"], d["end_line"], d["name"]))
    for t in k["tests"]:
        spans[t["file"]].append((t["line"], t["end_line"], zig_test_name(t["name"]) or None))

    def caller(f: str, n: int) -> str | None:
        around = [s for s in spans.get(f, []) if s[0] <= n <= s[1]]
        return max(around)[2] if around else None
    texts: dict[str, list[str]] = {}

    def code_part(f: str, n: int) -> str:
        if f not in texts:
            texts[f] = (tree / f).read_text(errors="replace").split("\n")
        t = texts[f][n - 1]
        if t.lstrip().startswith("\\\\"):  # a multiline string line
            return ""
        return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', t).split("//", 1)[0]
    out = {}
    for d in k["defs"]:
        us = [{**u, "caller": caller(u["file"], u["line"])} for u in k["uses"].get(d["where"], [])]
        have = {f"{u['file']}:{u['line']}" for u in us}
        word = re.compile(rf"(?<![\w@]){re.escape(d['name'])}\b")
        decls = []
        for h in subprocess.run(["rg", "--no-heading", "-n", "-w", "-t", "zig", d["name"], *r["count"]], cwd=tree,
                                capture_output=True, text=True).stdout.splitlines():
            f, n, _ = h.split(":", 2)
            w = f"{f}:{n}"
            if (w != d["where"] and w not in have and int(n) not in code.get(f, ())
                    and word.search(code_part(f, int(n)))):
                decls.append(w)
        out[d["where"]] = {"uses": us, "decls": decls,
                           "dispatch": [{"file": x.rsplit(":", 1)[0], "line": int(x.rsplit(":", 1)[1]),
                                         "caller": None} for x in k["dynamic"].get(d["where"], [])]}
    return out


def php_keys(tree: Path, what: str, *dirs: str) -> str:
    return subprocess.run(["php", "-d", "memory_limit=-1", str(HERE / "ml" / "phpkeys.php"), what, str(tree), *dirs],
                          capture_output=True, text=True, check=True).stdout


def php_str(s: str) -> str:
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def php_probe_setup(tree: Path) -> None:
    """`phpunit.rfx.xml`: the corpus' PHPUnit settings plus the extension that names the
    running test (untracked files: `clean` ignores them)."""
    probe = HERE / "ml" / "php" / "RfxProbe.php"
    (tree / "rfx-bootstrap.php").write_text(
        f"<?php\nrequire __DIR__ . '/vendor/autoload.php';\nrequire {php_str(str(probe))};\n")
    x = (tree / "phpunit.xml.dist").read_text()
    x = re.sub(r'bootstrap="[^"]*"', 'bootstrap="rfx-bootstrap.php"', x, count=1)
    x = x.replace("</phpunit>", '    <extensions>\n        <bootstrap class="RfxKeys\\RfxProbeExtension"/>\n'
                  "    </extensions>\n</phpunit>")
    (tree / "phpunit.rfx.xml").write_text(x)


def java_probe_setup(tree: Path) -> None:
    """Put the JUnit extension that names the running test into the work copy's tests
    (untracked files: `clean` ignores them)."""
    pkg = tree / "src" / "test" / "java" / "rfxprobe"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "RfxProbe.java").write_text((HERE / "ml" / "RfxProbe.java").read_text())
    res = tree / "src" / "test" / "resources"
    (res / "META-INF" / "services").mkdir(parents=True, exist_ok=True)
    (res / "META-INF" / "services" / "org.junit.jupiter.api.extension.Extension").write_text("rfxprobe.RfxProbe\n")
    (res / "junit-platform.properties").write_text("junit.jupiter.extensions.autodetection.enabled=true\n")


# ---------------------------------------------------------------------------
# definitions: {file (relative), name, recv, line, end, body}
# ---------------------------------------------------------------------------

# A decorator that caches a function's result: the function's body runs for the first
# call only, so a callee it calls runs in whichever test of the run comes first.
PY_CACHE_DECORATORS = {"cache", "lru_cache", "cached_property", "cached"}


def py_decorator_names(node) -> set[str]:
    """`@functools.lru_cache(maxsize=1)` -> {"lru_cache"}."""
    out = set()
    for dec in node.decorator_list:
        d = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(d, ast.Attribute):
            out.add(d.attr)
        elif isinstance(d, ast.Name):
            out.add(d.id)
    return out


def py_defs(tree: Path, scope: str) -> list[dict]:
    """Functions and methods; `body` is the line the marker goes on (the first
    statement after the docstring) and `indent` its column; `cached`: a decorator caches
    its result. One-line bodies are left out (`cached_defs` keeps them)."""
    out = []
    cached_defs = []
    for f in sorted((tree / scope).rglob("*.py")):
        src = f.read_text()
        mod = ast.parse(src)

        def visit(node, owner):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, ast.ClassDef):
                    visit(ch, ch.name)
                elif isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if py_decorator_names(ch) & PY_CACHE_DECORATORS:
                        cached_defs.append((str(f.relative_to(tree)), ch.lineno, ch.end_lineno))
                    body = ch.body
                    first = body[0]
                    doc = (isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant)
                           and isinstance(first.value.value, str))
                    if first.lineno == ch.lineno:
                        pass
                    elif doc and len(body) == 1:
                        out.append(dict(file=str(f.relative_to(tree)), name=ch.name, recv=owner,
                                        line=ch.lineno, end=ch.end_lineno,
                                        body=first.end_lineno + 1, indent=first.col_offset))
                    else:
                        st = body[1] if doc else first
                        out.append(dict(file=str(f.relative_to(tree)), name=ch.name, recv=owner,
                                        line=ch.lineno, end=ch.end_lineno,
                                        body=st.lineno, indent=st.col_offset))
                    visit(ch, owner)
                else:
                    visit(ch, owner)

        visit(mod, "")
    for d in out:
        d["cached"] = any(c == (d["file"], d["line"], d["end"]) for c in cached_defs)
    PY_CACHED[(str(tree), scope)] = cached_defs
    return out


PY_CACHED: dict[tuple[str, str], list[tuple[str, int, int]]] = {}


def py_behind_cache(tree: Path, scope: str, d: dict) -> bool:
    """`d` is cached, or one of its uses in the scope sits in a cached function: the
    marker then fires in the first test of the run that reaches it, not in each test
    that does (rich `_parse_version`, called only by the `@cache`d `load`; 2026-12-11)."""
    if (str(tree), scope) not in PY_CACHED:
        py_defs(tree, scope)
    cached = PY_CACHED[(str(tree), scope)]
    if any(c[:2] == (d["file"], d["line"]) for c in cached):
        return True
    hits = subprocess.run(["rg", "--no-heading", "-n", "-w", "-t", "py", d["name"], scope],
                          cwd=tree, capture_output=True, text=True).stdout.splitlines()
    for h in hits:
        path, line = h.split(":", 2)[:2]
        if any(c[0] == path and c[1] < int(line) <= c[2] for c in cached):
            return True
    return False


def defs(repo: str, tree: Path) -> list[dict]:
    r = REPOS[repo]
    if r["lang"] == "python":
        return py_defs(tree, r["scope"])
    if r["lang"] == "c":
        # A function a macro writes (`nghttp2_min_def(int8, …)`) has no name in the text.
        return [{**d, "recv": "", "lang": "c"} for d in c_keys(repo, tree)["defs"]
                if d["file"].startswith(r["scope"] + "/") and not d["macro"]]
    if r["lang"] == "cpp":
        # A method alone on its line (`--at path:line` names it), written in the text (not
        # by a macro), not an operator, constructor, destructor or gtest body; an
        # override is called through its base (C#'s rule).
        return [{**d, "recv": d["cls"].rsplit("::", 1)[-1], "lang": "cpp"} for d in cpp_keys(repo, tree)["defs"]
                if any(d["file"].startswith(s + "/") for s in r["scopes"]) and not d["macro"]
                and d["where"].count(":") == 1 and d["kind"] in ("FunctionDecl", "CXXMethodDecl")
                and re.fullmatch(r"[A-Za-z_]\w*", d["name"]) and d["name"] != "TestBody"
                and not d["overrides"] and not d["file"].endswith("_test.cc")]
    if r["lang"] == "zig":
        # `recv`: the container around it (a file struct's stem: `Image` in src/Image.zig).
        return [{**d, "lang": "zig"} for d in zig_keys(repo, tree)["defs"]
                if d["file"].startswith(r["scope"] + "/")]
    if r["lang"] == "java":
        out = subprocess.run(["java", str(HERE / "ml" / "JavaUses.java"), "defs", str(tree), r["scope"]],
                             capture_output=True, text=True, check=True, env=JAVA_ENV).stdout
        return [json.loads(l) for l in out.splitlines()]
    if r["lang"] == "kotlin":
        return [{**json.loads(l), "lang": "kotlin"} for l in kt_defs("defs", str(tree), *r["defs"]).splitlines()]
    if r["lang"] == "csharp":
        return [{**json.loads(l), "lang": "csharp"} for l in cs_keys(repo, tree, "defs").splitlines()]
    if r["lang"] == "php":
        return [{**json.loads(l), "lang": "php"} for l in php_keys(tree, "defs", r["scope"]).splitlines()]
    if r["lang"] == "ruby":
        out = subprocess.run([f"{RUBY_BIN}/ruby", str(HERE / "ml" / "rbkeys.rb"), "defs", str(tree), r["scope"]],
                             capture_output=True, text=True, check=True, env=RUBY_ENV).stdout
        return [{**json.loads(l), "lang": "ruby"} for l in out.splitlines()]
    if r["lang"] == "go":
        cmd = ["go", "run", str(HERE / "ml" / "godefs.go"), str(tree / r["scope"])]
    else:
        cmd = ["node", str(HERE / "ml" / "tsdefs.cjs"), str(tree / "node_modules" / "typescript"),
               str(tree / r["scope"])]
    rows = [json.loads(l) for l in subprocess.run(cmd, capture_output=True, text=True,
                                                  check=True).stdout.splitlines()]
    for d in rows:
        d["file"] = os.path.relpath(d["file"], tree)
    return rows


RUBY_HOOKS = {"initialize", "method_missing", "respond_to_missing?", "inherited", "included", "extended",
              "prepended", "to_s", "to_str", "to_proc", "to_ary", "to_hash", "inspect", "hash", "eql?",
              "each", "call", "coerce", "initialize_copy"}


# Whole-word occurrences a candidate's name has (`--hits`; 5-30 by default). A wider
# range (31-60) gives new probes once the default pool is used up.
HITS = (5, 30)


def candidates(repo: str, tree: Path) -> list[dict]:
    """Definitions whose name is defined once in the scope (`max_defs` times, Kotlin) and
    has `HITS` (5-30) whole-word occurrences in 2+ files of the language under `count`,
    in a stable (hash) order."""
    r = REPOS[repo]
    ds = defs(repo, tree)
    by_name = collections.Counter(d["name"] for d in ds)
    out = []
    for d in ds:
        if by_name[d["name"]] > r.get("max_defs", 1) or len(d["name"]) < 4 or d["name"] in ("constructor", "init"):
            continue
        # Kotlin: an override's calls on its base type (a library type: the name is
        # defined once) are not the compiler's uses of it; an operator runs without its
        # name; an `actual` is called through its `expect`; a local function or an
        # already deprecated one cannot take the callers key's marker.
        if d.get("lang") == "kotlin" and (set(d["mods"]) & {"override", "operator", "actual", "expect"}
                                          or d["local"] or "Deprecated" in d["annos"]):
            continue
        # C#: an override, an explicit interface member or one with no body (abstract,
        # extern, partial) cannot take the marker or is called through its base; an
        # operator or conversion is not a name; one already [Obsolete] stays out.
        if d.get("lang") == "csharp" and (set(d["mods"]) & {"override", "explicit", "abstract", "extern"}
                                          or (d["body"] < 0 and not d["arrow"]) or d["obsolete"]):
            continue
        # PHP: a method a parent class declares too is called through it (C#'s
        # `override`); a magic method runs without its name; a deprecated one stays out.
        if d.get("lang") == "php" and (d["overrides"] or d["name"].startswith("__") or d["deprecated"]):
            continue
        # Ruby: an override is called through its ancestor's name (PHP's rule); a setter
        # (`x=`) or an operator is no word; a hook runs without its name.
        if d.get("lang") == "ruby" and (d["overrides"] or not re.fullmatch(r"[a-z_]\w*[?!]?", d["name"])
                                        or d["name"] in RUBY_HOOKS):
            continue
        # Zig: a function that runs only at compile time (`fn T() type`) or that no test
        # build references (Zig compiles only what is referenced) has no code: neither
        # key sees its uses.
        if r["lang"] == "python" and py_behind_cache(tree, r["scope"], d):
            continue
        if d.get("lang") == "zig" and (d["ret"] == "type"
                                       or d["where"] not in set(zig_keys(repo, tree)["compiled"])):
            continue
        fixed = ["-F"] if not re.fullmatch(r"\w+", d["name"]) else []  # Ruby `blank?`
        hits = subprocess.run(["rg", "--no-heading", "-n", "-w", *fixed, "-t", RG_TYPE[r["lang"]],
                               *r.get("rg", []), d["name"], *r["count"]], cwd=tree, capture_output=True, text=True).stdout.splitlines()
        files = {h.split(":", 1)[0] for h in hits}
        if HITS[0] <= len(hits) <= HITS[1] and len(files) >= 2:
            out.append((hashlib.sha1(d["name"].encode()).hexdigest(), d))
    out.sort(key=lambda o: o[0])
    return [o[1] for o in out]


# ---------------------------------------------------------------------------
# markers
# ---------------------------------------------------------------------------

def with_marker(lang: str, src: bytes, d: dict, markfile: str) -> bytes:
    if lang == "php":
        # `body` is the byte after `{` (ml/phpkeys.php). One line per test.
        b = d["body"]
        assert src[b - 1:b] == b"{", (d, src[b - 1:b])
        m = (" if (isset($GLOBALS['__rfx_test']) && !isset($GLOBALS['__rfx_seen'][$GLOBALS['__rfx_test']])) {"
             " $GLOBALS['__rfx_seen'][$GLOBALS['__rfx_test']] = 1;"
             f" \\file_put_contents({php_str(markfile)}, $GLOBALS['__rfx_test'] . \"\\n\", \\FILE_APPEND); }}")
        return src[:b] + m.encode() + src[b:]
    if lang == "java":
        # `body` is a char offset (javac's). Java 8 API only (jsoup builds for 8). One
        # line per test: a system property remembers the tests already written.
        t = src.decode()
        b = d["body"]
        assert t[b - 1] == "{", (d, t[b - 1])
        m = ('{ String __rfx = System.getProperty("rfx.test"); '
             'if (__rfx != null && System.getProperty("rfx.seen." + __rfx) == null) { '
             'System.setProperty("rfx.seen." + __rfx, "1"); try { java.nio.file.Files.write('
             f'java.nio.file.Paths.get({json.dumps(markfile)}), (__rfx + "\\n").getBytes('
             'java.nio.charset.StandardCharsets.UTF_8), java.nio.file.StandardOpenOption.CREATE, '
             'java.nio.file.StandardOpenOption.APPEND); } catch (java.io.IOException __e) { '
             'throw new java.io.UncheckedIOException(__e); } } }')
        return (t[:b] + m + t[b:]).encode()
    if lang == "go":
        b = d["body"]
        assert src[b - 1:b] == b"{", (d, src[b - 1:b])
        return src[:b] + f' println("{MARK}");'.encode() + src[b:]
    if lang == "ts":
        u = src.decode().encode("utf-16-le")
        b = d["body"] * 2
        assert u[b - 2:b].decode("utf-16-le") == "{", d
        # One line per test (a hot function would write millions).
        # vitest's running task (`--includeTaskLocation` gives it its line): the name
        # alone is not enough, a file can hold two tests of the same name.
        m = ("{ const __rfx = (globalThis as any).__vitest_worker__?.current; "
             "const __rfx_k = JSON.stringify([__rfx?.file?.filepath, __rfx?.location?.line, "
             "__rfx?.type, __rfx?.fullName]); "
             "const __rfx_s = ((globalThis as any).__rfx_seen ??= new Set()); "
             "if (!__rfx_s.has(__rfx_k)) { __rfx_s.add(__rfx_k); "
             "(globalThis as any).process?.getBuiltinModule?.('fs')?.appendFileSync("
             f"{json.dumps(markfile)}, __rfx_k + '\\n') }} }}")
        return (u[:b].decode("utf-16-le") + m + u[b:].decode("utf-16-le")).encode()
    lines = src.decode().split("\n")
    what = '__import__("os").environ.get("PYTEST_CURRENT_TEST", "?")'
    if d.get("callers"):
        # The frame that called this function: "file:line:function".
        what = ('(lambda f: f"{f.f_code.co_filename}:{f.f_lineno}:{f.f_code.co_name}")'
                '(__import__("sys")._getframe(1))')
    # One line per value (a hot function would write millions); os.open leaves no
    # unclosed file object (click's pytest settings make that warning an error).
    m = (" " * d["indent"] + '(lambda s, k, os: k in s or (s.add(k), (lambda fd: (os.write(fd, (k + "\\n")'
         f'.encode()), os.close(fd)))(os.open({markfile!r}, os.O_WRONLY | os.O_APPEND | os.O_CREAT))))'
         f'(__import__("builtins").__dict__.setdefault("_rfx_seen", set()), {what}, __import__("os"))')
    lines.insert(d["body"] - 1, m)
    return "\n".join(lines).encode()


# ---------------------------------------------------------------------------
# runs: the set of raw test ids that ran the marker, or None (the run failed)
# ---------------------------------------------------------------------------

def run(repo: str, tree: Path, markfile: str) -> tuple[set[str] | None, str, dict]:
    r = REPOS[repo]
    cmd = list(r["test"])
    if "/" in cmd[0]:
        cmd[0] = str(tree / cmd[0])
    if r["lang"] == "ts":
        cmd += ["--includeTaskLocation"]
    # The output is read line by line and only its tail is kept: a Go marker in a hot
    # function prints millions of lines (2026-11-23: 42 GB held in memory). Past
    # HOT_MARKS marker lines the run stops; such a function is not a question.
    reached, failed, marks_seen, tail = set(), False, 0, collections.deque(maxlen=200)
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, errors="replace", env=JAVA_ENV if r["lang"] == "java" else None)
    try:
        for l in proc.stdout:
            if r["lang"] != "go" or MARK not in l:
                tail.append(l)
            if time.time() - t0 > 900:
                return None, "timeout", {}
            if r["lang"] != "go":
                continue
            if "[build failed]" in l or "[setup failed]" in l:
                failed = True
            if MARK not in l:
                continue
            marks_seen += 1
            if marks_seen > HOT_MARKS:
                return None, "hot", {}
            try:
                e = json.loads(l)
            except ValueError:
                continue
            if e.get("Test"):
                reached.add(e["Package"] + " " + e["Test"].split("/")[0])
        proc.wait()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    raw = "".join(tail)
    if r["lang"] == "go":
        return (None if failed or proc.returncode else reached), raw, {}
    if proc.returncode:
        return None, raw, {}
    # split("\n"), not splitlines(): a test name can hold U+2028.
    marks = Path(markfile).read_text().split("\n")[:-1] if Path(markfile).exists() else []
    if r["lang"] in ("java", "php"):
        return set(marks), raw, {}
    if r["lang"] == "ts":
        reached = set()
        for m in marks:
            p, line, kind, n = json.loads(m)
            reached.add("\0".join([p or "", str(line or ""), kind or "", n or ""]))
        return reached, raw, {}
    return {re.sub(r" \((?:setup|call|teardown)\)$", "", m) for m in marks if m != "?"}, raw, {}


def go_packages(tree: Path) -> dict[str, str]:
    out = subprocess.run(["go", "list", "-f", "{{.ImportPath}} {{.Dir}}", "./..."], cwd=tree,
                         capture_output=True, text=True, check=True).stdout
    return {l.split(" ", 1)[0]: os.path.relpath(l.split(" ", 1)[1], tree) for l in out.splitlines()}


def locate(repo: str, tree: Path, tid: str, locs: dict, cache: dict) -> str | None:
    """`path:line` of the definition of the test that `tid` names, or None."""
    lang = REPOS[repo]["lang"]
    if lang == "go":
        pkg, name = tid.split(" ", 1)
        if "pkgs" not in cache:
            cache["pkgs"] = go_packages(tree)
        d = cache["pkgs"].get(pkg)
        if d is None:
            return None
        hits = []
        for f in sorted((tree / d).glob("*_test.go")):
            for i, l in enumerate(f.read_text().split("\n")):
                if re.match(rf"func {re.escape(name)}\(", l):
                    hits.append(f"{os.path.relpath(f, tree)}:{i + 1}")
        return hits[0] if len(hits) == 1 else None
    if lang == "ts":
        # A suite hook (`beforeAll`) runs with the suite as its task: no test to name.
        path, line, kind, _ = tid.split("\0")
        if kind != "test" or not path or not line:
            return None
        return f"{os.path.relpath(path, tree)}:{line}"
    if lang == "java":
        # org.jsoup.nodes.ElementTest$Nested#method: the file of the top-level class,
        # the method's name line (in the nested class when there is one).
        cls, meth = tid.split("#", 1)
        top, *nested = cls.split("$")
        rel = None
        for d in ("src/test/java", "src/test/java11"):
            cand = f"{d}/{top.replace('.', '/')}.java"
            if (tree / cand).exists():
                rel = cand
        if rel is None:
            return None
        lines = (tree / rel).read_text().split("\n")
        start = 0
        for n in nested:
            start = next((i for i in range(start, len(lines))
                          if re.search(rf"\b(class|interface|record|enum)\s+{re.escape(n)}\b", lines[i])), None)
            if start is None:
                return None
        hits = [i for i in range(start, len(lines)) if re.search(rf"\bvoid\s+{re.escape(meth)}\s*\(", lines[i])]
        return f"{rel}:{hits[0] + 1}" if hits and (nested or len(hits) == 1) else None
    if lang == "kotlin":
        return kotlin_locate(tree, tid, cache)
    if lang == "php":
        # Class::method -> the name line in the class that declares it (inherited too).
        if "php" not in cache:
            rows = php_keys(tree, "tests", *[c for c in REPOS[repo]["count"] if c != REPOS[repo]["scope"]])
            cache["php"] = {(t := json.loads(l))["id"]: f"{t['file']}:{t['line']}" for l in rows.splitlines()}
        return cache["php"].get(tid)
    # python: tests/test_x.py::Class::test_name[params]
    # A parametrize id can hold `::` itself: drop the `[...]` part first.
    parts = re.sub(r"\[.*\]$", "", tid).split("::")
    path, chain = parts[0], parts[1:]
    f = tree / path
    if not f.exists() or not chain:
        return None
    node = ast.parse(f.read_text())
    for i, nm in enumerate(chain):
        kids = [c for c in ast.iter_child_nodes(node)
                if isinstance(c, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and c.name == nm]
        if not kids:
            return None
        # A name defined twice in one scope: the last definition replaces the first, and
        # pytest collects only that one (rich's `test_console.py` has two `test_soft_wrap`).
        node = kids[-1]
    return f"{path}:{node.lineno}"


def kotlin_locate(tree: Path, tid: str, cache: dict) -> str | None:
    """com.squareup.kotlinpoet.TypeSpecTest$Inner#method[0]: the line of the method's
    name, in the test class or (an inherited test) in the one test file that defines a
    method of that name. A Java test file is located too (the caller drops it)."""
    if "files" not in cache:
        cache["files"] = {}
        for f in sorted((tree / "kotlinpoet" / "src" / "jvmTest").rglob("*")):
            if f.suffix in (".kt", ".java"):
                cache["files"][os.path.relpath(f, tree)] = f.read_text().split("\n")
    cls, meth = tid.split("#", 1)
    meth = re.sub(r"\[.*\]$", "", meth)
    simple = cls.rsplit(".", 1)[-1].split("$")[-1]
    fun = re.compile(rf"\bfun\s+(?:`{re.escape(meth)}`|{re.escape(meth)})\s*\(|\bvoid\s+{re.escape(meth)}\s*\(")
    decl = re.compile(rf"\b(class|object|interface)\s+{re.escape(simple)}\b")
    for rel, lines in cache["files"].items():
        starts = [i for i, l in enumerate(lines) if decl.search(l)]
        if len(starts) != 1:
            continue
        hits = [i for i in range(starts[0], len(lines)) if fun.search(lines[i])]
        if hits:
            return f"{rel}:{hits[0] + 1}"
    hits = [f"{rel}:{i + 1}" for rel, lines in cache["files"].items() for i, l in enumerate(lines) if fun.search(l)]
    return hits[0] if len(hits) == 1 else None


def probe(repo: str, tree: Path, d: dict) -> dict:
    """The tests key of definition `d`, or a dict with `skip` saying why there is none."""
    lang = REPOS[repo]["lang"]
    f = tree / d["file"]
    src = f.read_bytes()
    where = f"{d['file']}:{d['line']}"
    base = {"name": d["name"], "where": where, "recv": d["recv"], "lang": lang}
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        markfile = os.path.join(tmp, "marks")
        f.write_bytes(with_marker(lang, src, d, markfile))
        t0 = time.time()
        try:
            reached, raw, locs = run(repo, tree, markfile)
        finally:
            f.write_bytes(src)
        secs = round(time.time() - t0)
    if reached is None:
        why = raw if raw in ("hot", "timeout") else "run failed"
        return {**base, "skip": why, "seconds": secs, "tail": raw[-2000:]}
    if not reached:
        return {**base, "skip": "no test", "seconds": secs}
    tests, cache = set(), {}
    for tid in sorted(reached):
        loc = locate(repo, tree, tid, locs, cache)
        if loc is None:
            return {**base, "skip": "unlocated", "unlocated": tid.replace("\0", " :: "), "seconds": secs}
        tests.add(loc)
    names = sorted(t.replace("\0", " :: ") for t in reached)
    return {**base, "tests": sorted(tests), "test_names": names, "seconds": secs}


def checker_uses(repo: str, tree: Path) -> dict[str, list[dict]]:
    """`path:line` of each definition -> every use the type checker resolves to it
    (ml/gouses, ml/tsuses.cjs): [{file, line, caller}]."""
    r = REPOS[repo]
    if r["lang"] == "kotlin":
        return kotlin_uses(repo, tree, candidates(repo, tree))
    if r["lang"] == "csharp":
        return json.loads(cs_keys(repo, tree, "uses"))
    if r["lang"] == "php":
        return json.loads(php_keys(tree, "uses", *r["count"]))
    if r["lang"] == "ruby":
        return {w: o["uses"] for w, o in rb_batch_run(repo, tree).items() if w != "_seconds"}
    if r["lang"] == "c":
        k = c_keys(repo, tree)
        return {f"{d['file']}:{d['line']}": {"uses": k["uses"].get(f"{d['file']}:{d['line']}", []), "dispatch": [],
                                             "decls": k["decls"].get(f"{d['file']}:{d['line']}", [])}
                for d in k["defs"]}
    if r["lang"] == "zig":
        return zig_uses(repo, tree)
    if r["lang"] == "cpp":
        k = cpp_keys(repo, tree)
        # A name a template leaves unresolved may be any definition's: don't-care.
        return {d["where"]: {"uses": k["uses"].get(d["where"], []),
                             "dispatch": k["dispatch"].get(d["where"], [])
                             + [{"file": x.rsplit(":", 1)[0], "line": int(x.rsplit(":", 1)[1]), "caller": None}
                                for x in k["dependent"].get(d["name"], [])],
                             "decls": k["decls"].get(d["where"], [])}
                for d in k["defs"]}
    if r["lang"] == "java":
        out = subprocess.run(["java", str(HERE / "ml" / "JavaUses.java"), "uses", str(tree), r["scope"],
                              java_classpath(tree), *r["count"]],
                             capture_output=True, text=True, check=True, env=JAVA_ENV).stdout
        rows = [json.loads(l) for l in out.splitlines()]
        return {f"{d['file']}:{d['line']}": {"uses": d["uses"], "dispatch": d["dispatch_uses"]} for d in rows}
    if r["lang"] == "go":
        cmd, cwd = ["go", "run", ".", str(tree), r["scope"]], HERE / "ml" / "gouses"
    else:
        cmd, cwd = ["node", str(HERE / "ml" / "tsuses.cjs"), str(tree / "node_modules" / "typescript"),
                    str(tree / r["tsconfig"]), str(tree / r["scope"])], tree
    out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=True).stdout
    rows = [json.loads(l) for l in out.splitlines()]
    return {f"{d['file']}:{d['line']}": d["uses"] or [] for d in rows}


def callers_key(repo: str, tree: Path, d: dict, uses: dict | None) -> dict:
    """The callers key of definition `d`: `sites` (the lines that use it, in the
    `count` dirs) and `callers` (the named functions around them). Go and TypeScript:
    from the type checker. Python: the callers the test run reaches (a lower bound)."""
    r = REPOS[repo]
    where = f"{d['file']}:{d['line']}"
    base = {"name": d["name"], "where": where, "recv": d["recv"], "lang": r["lang"]}
    inside = lambda f: any(c == "." or f == c or f.startswith(c + "/") for c in r["count"])
    if r["lang"] == "ruby":
        # The calls the test run made (a lower bound, as Python's).
        us = [u for u in uses.get(where, []) if inside(u["file"])]
        sites = {f"{u['file']}:{u['line']}" for u in us}
        callers = {u["caller"] for u in us if u["caller"]}
        return {**base, "source": "runtime", **split_dynamic(tree, d["name"], sites, callers)}
    if r["lang"] != "python":
        u_all = uses.get(where, [])
        # Java: calls javac resolves to a method this one overrides may run it (a call
        # on a base type): `dispatch_sites`, don't-care for a scorer.
        dispatch, decls = [], []
        if isinstance(u_all, dict):
            u_all, dispatch, decls = u_all["uses"], u_all["dispatch"], u_all.get("decls", [])
        us = [u for u in u_all if inside(u["file"])]
        sites = sorted({f"{u['file']}:{u['line']}" for u in us})
        extra = {"dispatch_sites": sorted({f"{u['file']}:{u['line']}" for u in dispatch if inside(u["file"])}
                                          - set(sites))} if r["lang"] in ("java", "csharp", "php", "cpp", "zig") else {}
        if r["lang"] in ("cpp", "zig"):
            extra["decl_sites"] = sorted({x for x in decls if inside(x.rsplit(":", 1)[0])} - set(sites))
        if r["lang"] == "c":
            # C: a prototype is a line a signature change touches, but no use: don't-care.
            # `value_sites`: the function as a value (a callback), not called there.
            extra = {"decl_sites": sorted({x for x in decls if inside(x.rsplit(":", 1)[0])} - set(sites)),
                     "value_sites": sorted({f"{u['file']}:{u['line']}" for u in us if not u["call"]})}
        return {**base, "source": "checker", "sites": sites,
                "callers": sorted({u["caller"] for u in us if u["caller"]}),
                "site_callers": {f"{u['file']}:{u['line']}": u["caller"] for u in us}, **extra}
    f = tree / d["file"]
    src = f.read_bytes()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as tmp:
        markfile = os.path.join(tmp, "marks")
        f.write_bytes(with_marker("python", src, {**d, "callers": True}, markfile))
        try:
            proc = subprocess.run([str(tree / r["test"][0]), *r["test"][1:]], cwd=tree,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=900)
        finally:
            f.write_bytes(src)
        if proc.returncode:
            return {**base, "skip": "run failed", "tail": proc.stdout[-2000:]}
        marks = Path(markfile).read_text().split("\n")[:-1] if Path(markfile).exists() else []
    sites, callers = set(), set()
    for m in marks:
        path, line, fn = m.rsplit(":", 2)
        p = os.path.relpath(path, tree)
        if p == d["file"] and int(line) > d["body"]:
            line = str(int(line) - 1)  # below the marker line, which the probe added
        if not p.startswith("..") and inside(p):
            sites.add(f"{p}:{line}")
            if fn not in ("<module>", "<lambda>", "<listcomp>", "<genexpr>"):
                callers.add(fn)
    return {**base, "source": "runtime", **split_dynamic(tree, d["name"], sites, callers)}


def split_dynamic(tree: Path, name: str, sites: set, callers: set) -> dict:
    """A runtime caller line that does not name the function (`callback(*args)`, a `for`
    over a generator, `__del__` from the collector) is a real call no static reader
    can see: it goes to `dynamic_sites`, out of the key, like the checker keys."""
    # `\b` only at a word edge: Ruby's `blank?` ends in a non-word character.
    word = re.compile(rf"\b{re.escape(name)}" + (r"\b" if re.match(r".*\w$", name) else ""))
    keep, dyn = [], []
    for s in sorted(sites):
        p, n = s.rsplit(":", 1)
        text = (tree / p).read_text().split("\n")[int(n) - 1]
        (keep if word.search(text) else dyn).append(s)
    return {"sites": keep, "dynamic_sites": dyn, "callers": sorted(callers),
            "note": "lower bound: only the callers the tests run"}


def clean(tree: Path) -> None:
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=tree,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit(f"{tree} has edits (a stopped probe?): restore with git checkout first\n{dirty}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["tests", "callers", "candidates", "prune"])
    ap.add_argument("--repos", nargs="+", default=list(REPOS))
    ap.add_argument("--per-repo", type=int, default=12)
    ap.add_argument("--max-tests", type=int, default=20)
    ap.add_argument("--max-probes", type=int, default=60, help="stop a repo after this many")
    ap.add_argument("--out")
    ap.add_argument("--hits", default="5-30", help="whole-word occurrences of a candidate's name")
    args = ap.parse_args()
    global HITS
    HITS = tuple(int(x) for x in args.hits.split("-"))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    if args.what == "candidates":
        for repo in args.repos:
            c = candidates(repo, KEYS_WORK / repo)
            print(repo, len(c), [f"{d['name']}@{d['file']}:{d['line']}" for d in c[:10]])
        return
    out_path = Path(args.out)
    if args.what == "prune":
        # Mark the Python probes the candidate rules now leave out (`py_behind_cache`):
        # their tests move to `pruned_tests`, so no scorer or session reads them.
        done = json.loads(out_path.read_text())
        for k in done["probes"]:
            r = REPOS.get(k["repo"])
            if not r or r["lang"] != "python" or "tests" not in k or args.repos and k["repo"] not in args.repos:
                continue
            file, line = k["where"].rsplit(":", 1)
            if py_behind_cache(KEYS_WORK / k["repo"], r["scope"], {"name": k["name"], "file": file, "line": int(line)}):
                k["pruned_tests"] = k.pop("tests")
                k["skip"] = "behind a cache"
                print(k["repo"], k["name"], k["where"], "-> behind a cache", flush=True)
        gone = {(k["repo"], k["where"]) for k in done["probes"] if k.get("skip") == "behind a cache"}
        for s in done.get("sessions", []):
            s["steps"] = [st for st in s["steps"] if (s["repo"], st["key"]["where"]) not in gone]
        out_path.write_text(json.dumps(done, indent=1) + "\n")
        return
    if args.what == "callers":
        # Every candidate gets a key; a scorer picks the ones with 1-25 sites.
        done = json.loads(out_path.read_text()) if out_path.exists() else {"keys": []}
        for repo in args.repos:
            tree = KEYS_WORK / repo
            clean(tree)
            have = {k["where"] for k in done["keys"] if k["repo"] == repo}
            uses = None if REPOS[repo]["lang"] == "python" else checker_uses(repo, tree)
            for d in candidates(repo, tree)[:args.max_probes]:
                if f"{d['file']}:{d['line']}" in have:
                    continue
                k = {"repo": repo, **callers_key(repo, tree, d, uses)}
                done["keys"].append(k)
                print(repo, k["name"], k["where"], "->", k.get("skip") or f"{len(k['sites'])} sites",
                      flush=True)
                out_path.write_text(json.dumps(done, indent=1) + "\n")
        return
    done = json.loads(out_path.read_text()) if out_path.exists() else {"sessions": [], "probes": []}
    for repo in args.repos:
        tree = KEYS_WORK / repo
        clean(tree)
        if REPOS[repo]["lang"] == "java":
            java_probe_setup(tree)
        if REPOS[repo]["lang"] == "php":
            php_probe_setup(tree)
        probes = [p for p in done["probes"] if p["repo"] == repo]
        # A probe that failed to locate a test is tried again (the locator may be fixed).
        probes = [p for p in probes if p.get("skip") != "unlocated"]
        # Kotlin, C# and PHP names repeat (`max_defs`): a probe is known by its place there.
        ident = ((lambda x: x["where"]) if REPOS[repo]["lang"] in ("kotlin", "csharp", "php", "ruby", "c", "cpp", "zig")
                 else (lambda x: x["name"]))
        tried = {ident(p) for p in probes}
        keep = lambda p: "tests" in p and 1 <= len(p["tests"]) <= args.max_tests
        n = 0
        batch = None
        if REPOS[repo]["lang"] in ("kotlin", "csharp", "ruby", "c", "cpp", "zig"):
            cands = [d for d in candidates(repo, tree)
                     if f"{d['file']}:{d['line']}" not in tried][:args.max_probes]
            batch = {"kotlin": kotlin_batch_probe, "csharp": cs_batch_probe,
                     "ruby": rb_batch_probe, "c": c_batch_probe,
                     "cpp": cpp_batch_probe, "zig": zig_batch_probe}[REPOS[repo]["lang"]](repo, tree, cands)
        for d in candidates(repo, tree):
            if sum(map(keep, probes)) >= args.per_repo or n >= args.max_probes:
                break
            if ident({"name": d["name"], "where": f"{d['file']}:{d['line']}"}) in tried:
                continue
            n += 1
            k = {"repo": repo, **(batch[f"{d['file']}:{d['line']}"] if batch is not None
                                  else probe(repo, tree, d))}
            probes.append(k)
            print(repo, k["name"], k["where"], "->",
                  k.get("skip", "") + (" " + k.get("unlocated", "") if k.get("unlocated") else "")
                  if "skip" in k else f"{len(k['tests'])} tests in {k['seconds']}s", flush=True)
            done["probes"] = [p for p in done["probes"] if p["repo"] != repo] + probes
            steps = [{"kind": "tests", "key": p, "expected": p["tests"]} for p in probes if keep(p)]
            done["sessions"] = [s for s in done["sessions"] if s["repo"] != repo] + [
                {"id": f"{repo}-session-tests", "repo": repo, "kind": "tests", "steps": steps}]
            out_path.write_text(json.dumps(done, indent=1) + "\n")
        print(f"{repo}: {sum(map(keep, probes))} questions -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
