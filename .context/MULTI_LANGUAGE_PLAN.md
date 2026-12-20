# Multi-language binder and tests walk — plan (2026-11-21, approved 2026-11-23)

> **2026-12-08:** `Spec::binds`, `Spec::walks`, `Spec::settings` and `Spec::string_uses`
> are gone. What each language supports is now one table, `src/parity.rs`
> (`docs/language-support.md`); read those names below as its cells.

Status: **steps 0–7 done; the step 6 near-miss loop stopped (2026-12-01).** D5 is met
for Rust, Go, TypeScript, Java and Zig; not for the other 7 languages. See "Standing".

## Standing (2026-12-01, 2.3.1 dev)

D5: S cost ≤ 0.85× A at equal or better accuracy, or +0.05 accuracy at ≤ 1.0× cost.
Sonnet 5.5, tests questions, held sessions, 6 trials per arm; pooled over every round
(the binaries differ between rounds). Arm L made 0 LSP calls in every round.

| language | corpus | rounds | S cost vs A | S acc | A acc | D5 | what stops it |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Rust | tokio and others | round 11 | 0.68× | 0.941 | 0.902 | met | (check 6k: 0.88× at 0.986 vs 0.971) |
| Go | fzf, gin | 14 clean questions | 0.58× | 0.998 | 0.995 | met | |
| TypeScript | hono | 1 | 0.84× | 0.964 | 0.955 | met, narrowly | |
| Java | jsoup | 1–2 | 0.83× | 0.967 | 0.946 | met | |
| Zig | zigimg | 2–3 | 0.66× | 0.994 | 0.953 | met | |
| C# | YamlDotNet | 1–3 | 0.86× | 0.946 | 0.948 | not met | walks through default-built interfaces list 169–315 tests |
| Kotlin | kotlinpoet | 1–4 | 0.88× | 0.979 | 0.987 | not met | walk recall gap (`addFileComment`, `TaggableTest`) |
| Python | click | 2–3 | 0.89× | 0.956 | 0.933 | not met | cost; GC and dunder callers (`__del__`), value-guarded hubs |
| C | nghttp2 | 1–4 | 0.90× | 0.950 | 0.936 | not met | big walks chosen by input data (HTTP/2 frames) |
| PHP | commonmark | 1–3 | 0.95× | 0.943 | 0.921 | not met | big walks chosen by input data (Markdown) |
| C++ | leveldb | 1–2 | 0.96× | 0.881 | 0.907 | not met | walk lists ~96 tests; the keys have 7–23 (data-driven compaction) |
| Ruby | liquid | 1–3 | 1.03× | 0.955 | 0.883 | not met | hub walks (`add_filters` 680 tests for 23); S checks with grep |

- S is cheaper than A in 11 of 12 languages and more accurate in 9.
- Every miss is a big walk where input data, not names or calls, chooses the wanted
  tests; or a recall gap found on held questions. The `likely` study (step 6f) found no
  static rule for the first kind.
- Fresh held questions left: Kotlin 2, Python 1, C# 0, Ruby 0. A new round needs a
  second corpus with keys.
- Not tried: a separate group for tests that only a default-built interface reaches
  (C#); GC and `__call__` callers (Python); the Kotlin `TaggableTest` recall gap (found
  on a held question, so a fix would not be blind).

## Why

Reflex supports 15 languages the same way for search, but the features that make it
a clear win over grep work only for Rust:

| Feature | Today |
| --- | --- |
| `search_code`, `list_locations`, `get_dependencies`, `analyze` | every language |
| `find_references` code-only filter (comments, strings) | every language (`line_filter.rs`) |
| `in` / `in_line` (the caller on each row), `in_test` | Rust only (`src/bind.rs`) |
| `--at path:line` (the uses of one definition) | Rust only (an error elsewhere) |
| `--tests` walk (tests that reach X, guards, `unset`, `likely`) | Rust only |

This was drift, not a decision. `AGENT_EDGE_PLAN.md` §2.3 specified call captures and
test rules for every grammar. The build followed the answer keys instead: the keys came
from `cargo check` and `cargo test`, so the binder was written for Rust only.

Measured win today (Rust only, Sonnet 5.5, live round 11, 2026-11-21): tests questions
0.941 vs grep's 0.902 at 0.68× its cost; code-only references 0.64–0.69× (2026-10-29).
Goal: the same kind of win in every language, through one engine, not 15 binders.

## What is Rust-specific today

Survey of `src/bind.rs` (5,893 lines) and the walk in `src/mcp.rs` (2026-11-21):

1. **Syntax.** `tree-sitter-rust` and its node kinds are written into the code:
   `function_item`, `impl_item`, `call_expression`, `field_expression`,
   `use_declaration`, `macro_invocation`, `if_expression`, `match_arm`,
   `let_declaration`. (`guard_of`, `exit_guard`, `enclosing_fns`, `bound_names`,
   `fn_params`, `collect_defs`, `caller`.)
2. **Name resolution.** `use` items, `Self::` / `Type::` / `module::` paths, crate and
   module layout (`crate_module`, `workspace_crates`, `Cargo.toml` dependencies),
   re-exports, item macros (`cfg_rt! { … }`).
3. **Receiver types.** Written types of `self`, parameters and `let`s;
   `Foo::new()`; field types; return types; `Option` / `Box` unwrapping; element types;
   generic bounds and closure parameters; trait hops (`impl Trait for Type`); `cfg`
   alias pairs. (`Cx`, `constructed_type`, `method_returns`, `field_decl`.)
4. **Tests.** `#[test]`, `#[tokio::test]`, `#[cfg(test)] mod` (`in_test_code`,
   `cfg_test`).
5. **Guard and setting text.** The guard rules read Rust *text*: `set_words`,
   `last_name`, `self_field`, `factor_word`, `or_clauses`, `fill_need`, `sets_word`,
   `line_sets`, `let_value`, `fn_tail`, `forwards`, `variant_of`, `param_need`. They
   look for `self.`, `let`, `.is_none()`, `.is_empty()`, `Type::Variant`, `.w(true)`,
   `w: v`, `w = v`.

Already language-neutral in idea (only the inputs are Rust): the walk itself
(`walk_tests`: levels, hubs, forwarders, possible hops, `likely`), the setting check
(`unset_tests`: masks, setters, the path search), the verdicts (`This` / `Other` /
`Possible`) and every output shape.

Already multi-language elsewhere in Reflex, so the port can reuse it:
- **Import resolution** for every language (`dependency_resolve.rs`, the
  `import_edges` view, package keys for Go, JVM, C#, Swift).
- **Symbols** for every grammar (`SYMBOL_QUERIES`, one combined query per language).
- **Test file names** (`pulse/extract/roles.rs` `is_test_file_name`: Go, Python,
  JS/TS, Java, C#, Ruby).

## Design

One engine, one spec per language. A spec is data and small functions, not a binder.

### Layer 1 — a neutral program model (new `src/bind/model.rs`)

Each parsed file becomes:
- **Functions:** name, line, owner type (impl, class, struct receiver), parameters with
  written types, test flag.
- **Calls:** callee name, line, receiver expression, arguments, enclosing function.
- **Conditions** as an expression tree, not text: `And`, `Or`, `Not`, `Path(self,
  [config, colors])`, `Call(name, args)`, `IsNone(x)`, `IsEmpty(x)`, `Compare`,
  `Variant(Type, Name)`, `Local(name)`. Each call carries its conditions: the nearest,
  the outer ones and the early exits (today's `guard_parts_outer`).
- **Writes:** field assignment, struct or object literal field, keyword argument,
  builder call with an argument, a local's value (today's `sets_word` / `let_value`).
- **Imports**, from the index's resolved import edges where they exist.

The guard rules (`set_words`, `or_clauses`, `fill_need`, the setter check) move onto
this tree. They stop reading Rust text. Each language maps its own idioms to the same
nodes:

| Idea | Rust | Go | TypeScript | Python |
| --- | --- | --- | --- | --- |
| self | `self.x` | receiver `s.x` | `this.x` | `self.x` |
| is none | `x.is_none()` | `x == nil` | `x == null`, `x === undefined`, `!x` | `x is None`, `not x` |
| is empty | `x.is_empty()` | `len(x) == 0` | `x.length === 0` | `not x`, `len(x) == 0` |
| a setting | `.w(true)`, `w: v`, `self.w = v` | `Config{W: v}`, `WithW()` options | `{ w: v }` options object, `this.w = v` | `f(w=v)`, `self.w = v` |
| test | `#[test]` | `func TestX(t *testing.T)` | `it(` / `test(` / `describe(` | `def test_*`, `class Test*` |

### Layer 2 — a spec per language (new `src/bind/lang/{rust,go,ts,python,…}.rs`)

- Tree-sitter node kinds for functions, owners, calls, fields, conditions, exits,
  writes and tests: a table, like `SYMBOL_QUERIES`.
- Name resolution: how an import names a file or package (reuse the index).
- Receiver typing rules: the written type, the constructor form (`Foo::new()`,
  `NewFoo()`, `new Foo()`, `Foo()`), field types, return types.
- Where the language cannot say a type (Python, JavaScript, Ruby), the verdict is
  `Possible`, as for an untyped Rust receiver today. A wrong `This` is worse than a
  `Possible`.

### Levels of support

Each language reaches these in order; each level ships on its own:

| Level | What it gives | Needs |
| --- | --- | --- |
| **L1** | `in` / `in_line` / `in_test` on every row; `rfx refs X --tests` (tests that use X directly) | function and test node kinds |
| **L2** | `--at` (the uses of one definition), `definitions` | imports + receiver typing |
| **L3** | the `--tests` walk with guards, `unset`, `likely` | the condition tree and writes |

L1 is cheap and useful: it can reach all 15 languages early.

## Measurement first

Rule kept from `AGENT_EDGE_PLAN.md` Phase 0: answer keys must not come from Reflex,
and no port ships without a measured win.

- **Tests keys** (which tests run X): the runtime probe of `tests_keys.py`, per
  ecosystem. Put a marker print at the start of X, run the tests, read which tests
  printed it. Go: `go test -v` (output per test). Python: pytest, with the test id
  from `PYTEST_CURRENT_TEST` written next to the marker. TypeScript/JavaScript:
  vitest or jest, with the test name from `expect.getState().currentTestName`.
- **Callers keys** (who calls X): add a required parameter and read the type checker's
  errors, as `compiler_keys.py` does with `cargo check`. Go: `go build ./...` and
  `go vet` for tests. TypeScript: `tsc --noEmit`. Python has no checker: the probe
  prints its caller (`inspect.stack()`), so the key holds the callers the tests run.
  That key is a lower bound; say so next to every Python number.
- **Corpora:** one well-tested, mid-size project per language, pinned to a commit.
  Candidates: Go `spf13/cobra` or `gin-gonic/gin`; TypeScript `colinhacks/zod` or
  `date-fns`; Python `pallets/click` or `encode/httpx`. Chosen in step 0 by test-suite
  speed and size.
- **Scorers:** `score_all.py`, `score_at.py`, `vspool.py` and `pr.py` take the language
  from the key, not from a Rust scope.
- **Competitor:** the same arm `L` as for Rust (a language server through Claude
  Code's `LSP` tool: gopls, typescript-language-server, pyright). In typed languages
  the language server is the strong competitor for "who calls X"; the guard check is
  where Reflex should still win. Measure both.

## Steps

0. **Keys and corpora for Go, TypeScript and Python.** Probe scripts, pinned corpora,
   offline scorers that take any language. Gate: keys checked by hand on a sample of 5
   questions per language.
1. **The neutral model, Rust only, no change in results.** Move `bind.rs` and the walk
   onto the model; Rust becomes the first spec. Gate: every Rust offline score exactly
   as before (walk11: recall 0.989, walk F1 0.781, likely-first F1 0.790; `--at` site
   F1 0.989 tuning, 0.953 / 0.951 held out), all tests pass, walk time not slower than
   +10 %.
2. **L1 for all 15 languages.** Function and test kinds per grammar, fixture tests per
   language. Gate: `in_test` matches the probe keys' direct tests on the three new
   corpora.
3. **Go: L2, then L3.** Go first: written types, one way to build values, a compiler
   for keys. It proves the model on a second language. Gate: offline `--at` site F1
   ≥ 0.90 and better than plain `refs`; walk recall ≥ 0.95; live Sonnet round S vs A
   (and L) meets D5.
4. **TypeScript: L2, then L3.** Most users. Classes, `this`, options objects, imports.
   Same gates. JavaScript, Vue and Svelte share this spec with fewer types.
5. **Python: L2, then L3.** The dynamic case: more `Possible`, keys from the runtime
   probe. Gates set from step 3–4 numbers, stated before the run.
6. **The rest:** Java, Kotlin, C# (typed, close to Go and TS), then PHP, Ruby, C, C++,
   Zig. A language may stop at L1 or L2 when L3 does not beat grep; that is recorded
   here, not hidden.
7. **Docs and routing,** each time a level ships: remove "Rust only" from
   `CLAUDE.md`, `MCP_INSTRUCTIONS`, `plugins/reflex/skills/reflex/SKILL.md` and
   `hooks/routing.md` (those three change together); `--at` on a language with no L2
   says so in `warnings` instead of an error.

## Risks

- **Overfitting.** The guard rules were tuned on 33 Rust questions. Before step 1,
  re-score walk11 on held-out Rust questions (`holdout_keys.py`). A rule that only
  fits ripgrep's printer should not be ported.
- **Idioms differ.** Settings are options objects in TypeScript, keyword arguments in
  Python, functional options in Go. The setting check may need new write kinds per
  language; each is measured, not assumed.
- **Dynamic dispatch.** Python and JavaScript receivers often have no written type.
  L2 precision will be lower there; `Possible` keeps it honest.
- **Speed.** The walk takes up to ~13 s per question on ripgrep today. More languages
  must not make Rust slower (step 1 gate).
- **Language servers.** In typed languages they know the exact callers. If Reflex
  only ties them on "who calls X", the claim becomes the guard check and the cost, not
  the callers.

## Decisions for approval

1. Build one engine with a spec per language (not one binder per language).
2. Keys first (step 0), and a no-change refactor on Rust (step 1), before any new
   language.
3. Order: L1 everywhere, then Go, TypeScript, Python, then the rest.
4. Corpora: one per language from the candidates above, picked in step 0.

## Step 0 log (2026-11-23, Reflex 2.3.1 dev)

### Corpora (pinned in `benches/efficacy/repos.md`)

Chosen by test-suite speed (the probe runs the whole suite once per question) and size:

| Language | Corpus | Source lines | Tests | Suite time | Why |
| --- | --- | --- | --- | --- | --- |
| Go | `junegunn/fzf` v0.75.0 | 27,283 | 294 | 3.7 s | Option-driven CLI, like delta; mid-size |
| TypeScript | `honojs/hono` v4.13.21 | 26,797 | 5,137 | 11 s | Classes, options objects, colocated `src/**/*.test.ts` |
| Python | `pallets/click` 8.5.1 | 12,706 | 2,434 | 4.8 s | `Context` settings, many guards |

Rejected: cobra (6.9k lines) and gin (8.1k lines) are too small for a deep walk; zod
needs the `nub` package manager and its test setup throws on any console output;
marked's tests are Markdown spec files run by one runner (no distinct test functions);
date-fns is flat (each function has its own test file); httpx's suite ran past 10
minutes. hono's `build/` tests (5 failures without a build) are outside the `src` scope.

### Keys (`benches/efficacy/ml_keys.py`)

- **Tests keys** (`ml_keys.py tests`): the runtime probe. The marker goes where the
  language's own parser says the body starts (`ml/godefs.go` with `go/ast`,
  `ml/tsdefs.cjs` with the corpus's TypeScript, Python `ast`), never where Reflex says.
  - Go: `println` marker; `go test -json -parallel 1` names the running test; subtests
    count as their top-level `TestX`.
  - TypeScript: the marker appends vitest's `expect.getState()` test path and name to a
    file (`globalThis[Symbol.for('$$jest-matchers-object')]`,
    `process.getBuiltinModule('fs')`); the JSON reporter with `--includeTaskLocation`
    gives the `it(` line.
  - Python: the marker appends `PYTEST_CURRENT_TEST` to a file, with `with open(...)`
    after the docstring (click's pytest settings make an unclosed file an error).
- **Callers keys** (`ml_keys.py callers`): changed from the plan. Adding a parameter and
  reading the errors does not work in Go: a package that fails to compile stops every
  package that imports it, so their callers are never reported. Instead the type
  checker resolves every identifier: Go `golang.org/x/tools/go/packages` + `go/types`
  (`ml/gouses`), TypeScript the checker API on `tsconfig.spec.json` (`ml/tsuses.cjs`).
  Same answer as the compiler errors, one pass per corpus, no edits. Import and export
  specifiers are left out (as Rust `use` lines). Python: the marker writes its caller
  frame during the test run; that key is a lower bound (only the callers tests reach).
- Hand check of callers keys (5 per language, vs `rg -w`): every `rg`-only line in fzf
  and hono was a comment, a string, an import/export list or a different same-name
  local (`restart` closure in fzf `core.go`). No key-only line.
- **Hot functions (2026-11-23).** The first full run held 42 GB: fzf's
  `Chars.IsBytes` is called millions of times, a Go `println` marker printed on every
  call, and the script read the whole `go test -json` output into memory. Fixed: the
  output is read line by line (only a 200-line tail is kept) and past 2,000,000 marker
  lines the run stops and the probe is recorded as `hot` (5 s, 162 MB peak on the same
  probe). The TypeScript and Python markers now write each test once (a `Set` on
  `globalThis` / `builtins`); the keys of 3 re-run probes were identical.

### Results (2026-11-23)

Tests keys (`benches/efficacy/tasks/ml_tests_keys.json`): 40 questions per corpus, each
reached by 1-20 tests (the Rust rule). Every probe is kept in `probes`, hubs too, so
another set can be cut without a test run.

| Corpus | Probes | Questions | Median tests | Probes over 20 tests | Dropped |
| --- | --- | --- | --- | --- | --- |
| fzf | 63 | 40 | 3 | 1 | 20 no test, 2 hot |
| hono | 80 | 40 | 5 | 31 | 9 unlocated |
| click | 63 | 40 | 5 | 17 | 5 no test, 1 unlocated |

- hono unlocated: tests made by a helper in a shared case file (the router suites;
  vitest gives no line in the test file) and code that runs when a test file loads
  (the task is the file's suite). Both drop the question, as a test made by a macro
  does in Rust.
- Callers keys (`tasks/ml_callers_keys.json`): every candidate; 1-25 sites: fzf 151 of
  156, hono 144 of 159, click 60 of 78. click: 5 keys had runtime callers whose line
  does not name the function (a callback, a `for` over a generator, `__del__`,
  `fileno` from `input()`); they go to `dynamic_sites`, out of the key. A first run
  put same-file sites 1 line low (the marker adds a line); fixed.
- **Gate (test alone, `ml/check_tests_keys.py`):** 5 questions per corpus; each key
  test (up to 4 per question, 52 in all) run alone with the marker printed it; 1
  non-key test of the same file per question (15) did not. Notes: vitest is run by
  `file:line` (an `it.each` line runs all its cases; one hono test fails alone because
  it depends on the test before it, which does not change what it runs).
- Baseline on these corpora (2.3.1 dev): `rfx refs X` works (plain text binding);
  `--at` fails ("only Rust definitions can be bound for now"); `--tests` finds 0 tests
  (no Go/TS/Python row is marked `in_test`).

## Step 1: the neutral model (2026-11-24, 2.3.1 dev) — done

- `src/bind.rs` is now `src/bind/`: `model.rs` (verdicts, `Def`, `Binding`, `LineFn`,
  guards: the shapes every spec answers in), `rust.rs` (the Rust spec, every level),
  `walk.rs` (the tests walk, moved out of `src/mcp.rs`, ~1,870 lines) and `mod.rs`
  (the `Spec` trait, `spec_for(path)`, and dispatchers that group lines by language).
- `Spec` methods by level. L1: `enclosing_fns`, `in_test_code`, `bodies_name`. L2:
  `bind`, `type_def_pattern`. L3: `walks`. The defaults say "not for this language"
  (`bind` keeps today's error text).
- **Scope change:** the guard rules (`guards`, `guard_parts`, `sets_word`, `line_sets`
  …) did not move behind the trait. They read Rust source and Rust guard text; the walk
  calls them directly, re-exported from `bind`. They move behind the spec in step 3, so
  that Go and Rust shape that part of the trait together, not Rust alone.
- **Gate (byte-for-byte).** 938 runs: every Rust question of the offline sets (tests
  keys 2–3 and holdouts on ripgrep, tokio, delta: `--at --tests` in JSON and text;
  `--at` keys of sessions.json and both at-holdouts: `--at` JSON, plain `refs`, `--tests`
  with no `--at`). Old binary = walk28 (same source as d45f62c), new = the refactor.
  **0 of 938 differ.** All tests pass (1,555, 0 failed). Walk time in the parallel
  gate run: 4,119.9 s → 3,911.1 s (−5.1 %, rough). The offline scores are therefore
  unchanged by construction.
- **Time gate (sequential, 2026-11-24).** walk28 and the step 2 binary (step 1 + L1
  tables) in turns on each set 3 question: delta 29 questions 93.9 s → 94.1 s (+0.3 %),
  tokio 17 questions 490.1 s → 489.0 s (−0.2 %). Within +10 %.

## Step 2: L1 for every language with a grammar (2026-11-24, 2.3.1 dev) — done

- `src/bind/table.rs`: one table per language (function node kinds, anonymous function
  kinds, call kinds, a test rule) for Go, Python, TypeScript, JavaScript, Java, Kotlin,
  C#, PHP, Ruby, C, C++ and Zig. Not yet: Swift (no grammar), Vue and Svelte.
- Test rules: Go `Test/Benchmark/Fuzz/Example` in `_test.go`; Python `test*` in
  `test_*.py` / `*_test.py`, in a `Test*` or `TestCase` class; JS/TS `it` / `test` /
  `specify` calls (member and call chains: `it.each(...)(...)`, named by their string);
  Java/Kotlin `@Test`-style annotations; C# `[Test]`, `[Fact]`, `[TestMethod]` …; PHP
  `test*` methods, `@test`, `#[Test]`; Ruby `def test_*` and blocks in test files;
  C/C++ `TEST`, `TEST_F`, `TEST_CASE` …; Zig `test` declarations.
- A function nested in a test is part of the test (a click command defined in the
  test, a React component inside `it(...)`): first score without it, click direct
  recall 0.743, hono 0.881.
- `in_test_code` (test helpers, for the walk): a test file name
  (`roles::is_test_file_name`) or a `tests` / `test` / `__tests__` / `spec` / `testing`
  directory.
- `defines` stays None outside Rust: the `definitions` hint is unchanged.
- **Gate (`benches/efficacy/score_l1.py`, offline).** `rfx refs X --tests --json` on
  the 40 tests-key questions per corpus. "Direct" = key tests whose body names X in
  code (comments and docstrings dropped):

  | Corpus | Direct key tests found | Listed tests in the key |
  | --- | --- | --- |
  | fzf (Go) | 70 of 70 | 70 of 74 (0.946) |
  | hono (TS) | 117 of 118 | 117 of 141 (0.830) |
  | click (Python) | 67 of 67 | 67 of 81 (0.827) |

  The hono miss: vitest puts a `test.each` case on the line of the template, not the
  call. The listed tests outside the key use another function of the same name
  (`open`, `digest`, `write_text`): that is L2 (`--at`), not L1.
- Rust unchanged: the 938-run byte gate again with the L1 binary, 0 differ. All tests
  pass (1,561, 0 failed).

## Step 3: Go L2 and L3 (2026-11-24, 2.3.1 dev)

### L2: `--at` (`src/bind/go.rs`)

- Go's own name rules, from what is written (module doc of `go.rs`): a function is used
  by its package (same directory and package clause), by importers (`q.F`) and by dot
  imports; a method `T.M` by `x.M` where `x`'s type is `T`, `*T` or a struct embedding
  `T`, and by method expressions. `x`'s type: receivers, parameters, `var`, `:=` of a
  composite literal, `&T{}`, `new`, results of functions and methods, fields (through
  embedding and anonymous structs), elements of slices, maps and channels, type
  assertions, single-type `case T:`, package `var` / `const` (iota blocks).
- An interface that declares `M`, or an unknown type: `possible`. The checker's key
  resolves an interface call to the interface method, not to `T.M`.
- `Spec::binds()` (Rust, Go): several same-name definitions earn the `at` hint.
- **Gate (`benches/efficacy/score_ml_at.py`, offline; keys with 1–25 sites).**

  | Keys | Plain `refs` site F1 | `--at` site F1 | Callers F1 |
  | --- | --- | --- | --- |
  | fzf tune (71) | 0.931 | 1.000 | 0.994 |
  | fzf held (80) | 0.888 | 0.988 first score, 1.000 now | 0.977 |
  | gin (115, blind) | 0.880 | **0.987 first score**, 1.000 now | 0.997 |

  The first gin score was blind (no rule fitted on gin). Its misses: a root-package
  type read as a builtin (`""` was both), an anonymous struct's field
  (`tt.v.ValidateStruct`), locals in a package `var`'s function literal. The fzf held
  miss was a package `const` in an iota block (`Esc.Byte()`).

### L3: the tests walk

- The walk calls the spec for its guards and bound names (`Spec::guard_parts_outer`,
  `Spec::bound_names`). Go guards: `if` / `else of if`, `for` / `for range`, `switch
  … => case …`, `&&` / `||`, early exits (`if C { return }` → `unless C`; `panic`,
  `os.Exit`, `log.Fatal…`, `t.Fatal…`, `t.Skip…`).
- The setting check (`unset`) stays Rust only (`Spec::settings()`): it reads Rust
  setters (`.w(v)`, `w: v`). (2026-12-18: Python has a reader too; see "The setting
  check in Python" at the end. Go still has none.)
- A use inside a package `var`'s value has the var as its caller, and the var is an
  `--at` target (gin's `var engine = sync.OnceValue(func() *gin.Engine {…})`).
- Dispatch: a `possible` line through an interface that the target's type satisfies
  (every method of it) is a call for the walk (`BoundLine::dispatch`); `--at` still
  lists it as possible. Standard-library interfaces are listed (`STD_INTERFACES`:
  `http.Handler`, `io.Writer`, …), as the spec reads no source outside the module.
  gin's tests reach `Engine.ServeHTTP` only through `PerformRequest(r http.Handler, …)`.
- A per-thread `Cx` cache (`shared_cx`): a walk binds dozens of functions of the same
  packages. Each folder's stamp (its mtime, each `.go` and `go.mod` size and mtime) is
  checked before each call; any change drops the cache. fzf `is24` walk 18.6 → 4.6 s;
  slowest fzf held walk 28.5 → 4.5 s.
- **Gate (`benches/efficacy/score_ml_walk.py`, offline; keys `ml_tests_keys.json`,
  `ml_tests_keys_gin.json`).**

  | Probes | Walk recall | Walk F1 |
  | --- | --- | --- |
  | fzf tune (15) | 1.000 | 0.687 → 0.748 (stores) |
  | fzf held (26, blind) | **1.000** | 0.814 → 0.834 (stores) |
  | gin (17) | **0.900 first score (blind)**, 0.941 with package vars, 0.982 with dispatch | 0.850 → 0.806 |

  gin's misses left: `ByName` (2 tests through `ginS`), `safeInt8` (130 tests; 0.78).
- Function values (after live rounds 1 and 2): a use that is not a call carries the
  guard `as a value: …` / `passed as a value: …`. A function stored in a field or a
  map (`x.f = F`, `m[k] = F`; `BoundLine::stored`) is not followed up: whoever calls
  that value runs it, not the callers of the function that stores it. fzf's
  `BuildPattern` stores `algo.EqualMatch`, so every test that built a pattern was
  listed for `ToRunes`. Passed, returned and local values are still followed.

### Live: Sonnet 5.5, tests sessions (fzf held 8, gin 8), 3 trials per arm

Prompt: "Which unit tests … run it … List each test function (`func TestX(t
*testing.T)`; a subtest counts as its `TestX`) by the line of its `func`". Graded by
F1 on the key's tests (`session_bench.grade_tests`, Go branch). A and L from round 1;
S rerun after each change. Cost is API-equivalent (Max plan), median ratio vs A.

| Round | S change | S cost vs A | S acc | A acc | L acc (cost vs A) |
| --- | --- | --- | --- | --- | --- |
| 1 | walk as offline | 0.56× | 0.940 | 0.958 | 0.954 (1.14×) |
| 2 | `as a value` guard | 0.51× | 0.942 | | |
| 3 | stored values not followed | **0.58×** | **0.954** | 0.958 | 0.954 (1.14×) |

- Arm L never called the LSP tool (0 calls in 6 sessions), as on Rust.
- Two questions are bench faults that hit every arm the same:
  - `NormalizeRunes`: the key's second test is `FuzzRunePrefilter`; the prompt asks
    for `func TestX` only, and no arm lists a fuzz test. Fix the prompt (name
    `FuzzX` too) before the next Go round.
  - `CustomRecoveryWithWriter`: `ginS` builds its engine once
    (`sync.OnceValue(gin.Default)`), so the marker fires only in the first `ginS`
    test; every arm lists the other 9. A matched the key once by luck (0.96).
- Without those two: **S 0.998, A 0.995, L 0.998** (42 answers each). S at 0.58× A's
  cost and about 0.5× L's at equal or better accuracy: **D5 met on Go**. On all 48
  answers S is 0.004 under A (that one lucky A trial).

### Rust unchanged

- Byte gate (`gate1.py`, 938 Rust runs: every tests key set, every `--at` key): 0 differ.
- Time, sequential, step 2 and step 3 binaries taking turns per question: delta 29
  questions 91.4 s → 92.0 s (+0.6 %), tokio 17 questions 445.8 s → 444.4 s (−0.3 %).
- Full suite: 1,569 passed, 0 failed.

## Step 4: TypeScript L2 and L3 (2026-11-25, 2.3.1 dev)

### L2: `--at` (`src/bind/ts.rs`, one spec for TypeScript and JavaScript)

- Grammar: `.ts` / `.mts` / `.cts` parse with tree-sitter-typescript, every other file
  with its TSX grammar.
- A function is used by its name in its own module (scopes, hoisting, shadowing) and
  through imports: named, renamed (`import { run as go }`: every line naming `go`
  is bound too), default, `import * as ns` (`ns.run`), and re-exports (`export { x }
  from`, `export * as ns`, `export *`; depth 16, cycle guard). Only relative
  specifiers resolve (`.js` → `.ts` / `.tsx`, `/index.*`); a package import is
  External.
- A method `C.m` is used by `x.m` where `x`'s class is `C` or a subclass: `this` /
  `super` (arrows keep the outer `this`), `new C`, a written type (annotation,
  generic), `as` / `satisfies`, a field's type or value, a `get` accessor's return
  type, `x instanceof C` narrowing (if, ternary, `&&`), an untyped callback
  parameter typed by the called function's `cb: (s: X) => …`. Static `C.m`.
  A method of a top-level object literal (`const X = { m() {} }`) is used by `X.m`.
  Anything else naming `m`: `possible`.
- Held values (`BoundLine::stored`): `x.f = F`, `m[k] = F`, a class field `f = F`
  (through parens, ternaries, `??`, `||`, `&&`), and a value only compared
  (`=== errorHandler`).
- **Gate (`score_ml_at.py`, offline; hono keys with 1–25 sites, checker keys).**

  | Keys | Plain `refs` site F1 | `--at` site F1 | Callers F1 |
  | --- | --- | --- | --- |
  | hono tune (72) | 0.763 | 0.973 first score, **0.995** now | 0.968 |
  | hono held (79, blind) | 0.767 | **0.965** | 0.911 |

  Callers F1 counts library lines only: the checker names a test's caller by its
  `it` callback, Reflex by the test. Held misses: `c.req.queries`,
  `setRenderer` / `addValidatedData` (possible); 2 errors (`createApp`,
  `createHandlers`): tree-sitter-typescript 0.23.2 fails on the interface of generic
  call signatures in `src/helper/factory/index.ts` (lines 20–25), and lines 26–375
  become one ERROR node. A grammar limit; not worked around.

### L3: the tests walk

- Tests: `it` / `test` calls (`it.each(t)('x', fn)`, `.skip`, `.only`), named by the
  line where their last call's arguments open (vitest's `location.line`).
- Setup code (`Spec::setup_tests`, `table.rs`): a use that no function holds, in a
  `describe` / `suite` / `context` body or hook (`beforeEach`), or at the top level
  of a test file, counts for every test of that scope.
- Guards: if / else of if, ternary, loops, `switch` cases, the left side of `&&` /
  `||` / `??`, early exits; "as a value" / "passed as a value" for a function value.
- **Gate (`score_ml_walk.py`, offline; runtime keys `ml_tests_keys.json`).**

  | Probes | Walk recall | Walk F1 |
  | --- | --- | --- |
  | hono tune (35) | 0.691 first → 0.807 describe setup → **0.843** | 0.686 → 0.783 |
  | hono held (36) | **0.847 first score (blind)**, 0.872 with alias lines | 0.731 → 0.741 |

- **The recall gate (≥ 0.95) is not met.** The misses are run-time dispatch that no
  static reading follows:
  - class-field defaults called later (`notFoundHandler`, `errorHandler`);
  - a function stored through a ternary (`getPathNoStrict`);
  - JSX tag lookup through `import * as intrinsicElementTags` (`composeRef`,
    `useMemo`, `useCallback`);
  - `toString` coercion (`resolveCallbackSync`, 0);
  - the `hc` client `Proxy` (`deepMerge` 0.04, `replaceUrlParam` 0.34);
  - `compose`'s `dispatch` (784 tests, 0.05).
  Without the 6 dispatch probes, tune recall is about 0.996.
- Over-listing: a function every render runs under a value guard lists every JSX
  test (`styleObjectForEach`: 461 tests for a key of 41, F1 0.10; its `likely`
  list holds 108).

### Live: Sonnet 5.5, tests sessions (hono held, 2 × 8 questions), 6 trials per arm

Prompt: "… List each test function (an `it(…)` or `test(…)` call; an `it.each(…)`
counts once) by the line of that call". Graded by `session_bench.grade_ts_tests`: an
answered line inside a test, or on the first line of its call, counts as that test.
Probes with more than 60 key tests are left out (`--max-tests 60`: `dispatch`, 784).
Arm L loads `plugins/lsp-ts` (typescript-language-server 6.1.0, typescript 6.0.3,
installed in `/scratch/cache/npm-ts`). Cost is API-equivalent (Max plan).

| Arm | Cost vs A (median) | Accuracy | Session 1 (long lists) | Session 2 |
| --- | --- | --- | --- | --- |
| A | 1.00× | 0.955 | $1.153, 0.932 | $0.416, 0.978 |
| L | 1.01× | 0.962 | $1.183, 0.941 | $0.410, 0.982 |
| S | **0.84×** | **0.964** | $1.024, 0.933 | $0.329, 0.995 |

- **D5 met, narrowly** (≤ 0.85× at equal or better accuracy). Trials 1–3 alone: 0.82×,
  0.961 vs 0.951. S ran the walk once per question.
- S costs more than A on `styleObjectForEach` ($0.168 vs $0.141: it reads the bodies
  of the 461 walked tests) and is less exact on `getCookie` (0.92 vs 0.96; the walk
  has full recall there, the agent narrowed too far).
- `childrenToString` scores 0.55–0.63 in every arm: it runs only when a child throws
  a Promise, and agents list the 15 tests that render `Suspense` / `ErrorBoundary`.
- Arm L never called the LSP tool (0 calls in 12 sessions), as on Rust and Go.
- Next for TS: fewer tests on value-guarded hubs (the gap on session 1); the dispatch
  misses above.

### Rust and Go unchanged

- Byte gate (938 Rust runs): 0 differ.
- Time, sequential, step 3 and step 4 binaries taking turns per question: delta 29
  questions 97.3 s → 97.0 s (−0.4 %), tokio 17 questions 472.5 s → 473.3 s (+0.2 %).
- Go walk re-scored: fzf tune 1.000 / 0.748, fzf held 1.000 / 0.834, gin 0.982 / 0.806
  (recall / F1), as in step 3.
- Full suite: 1,575 passed, 0 failed (`test_is_git_repo` skipped: it fails in the
  sandbox).

## Step 5: Python L2 and L3 (2026-11-25, 2.3.1 dev) — landed, gates not met

### Gates, stated before the Python spec exists (2026-11-25)

The callers key is the runtime one (`ml_keys.py`: the marker writes its caller frame
during the test run). It is a lower bound: a true site that no test runs counts as an
extra. So site F1 alone punishes a correct `This`, and precision needs a hand check.

- Baseline (scope `.`, lines outside `src/` and `tests/` don't-care; 179 of the 305
  key sites are in `tests/`): plain `refs` site F1 **0.809** tune (25 keys), **0.809**
  held (35 keys); `--at` errors on all 60.
- **L2 gate (click held, scored once, blind):** `--at` site recall ≥ **0.95** against
  the key; site F1 above plain `refs`; a hand check of 20 `This` lines that are not in
  the key (seeded sample): ≥ 18 are uses of that definition.
- **L3 gate (click held, blind first score reported):** walk recall ≥ **0.90**. Go
  reached 0.98–1.00, TypeScript 0.87 (run-time dispatch); click calls command
  callbacks through `ctx.invoke(self.callback, …)`, so 0.95 is not expected.
- **Live gate (deciding, as in steps 3–4):** a Sonnet 5.5 round S vs A and L
  (pyright) meets D5.

### L2: `--at` (`src/bind/py.rs`, 2026-11-25)

A receiver is typed statically: `self` / `cls`, `C(...)`, annotations (`Optional`, `|`,
string annotations, `type[C]`), return annotations (else the `return` values), fields
(class level, `self.x`, `@property`), `isinstance` narrowing, `super()`, pytest fixtures
(the same file, then each `conftest.py` up the tree), `with … as` (`__enter__`), the
element type of `for` loops and comprehensions, tuple unpacking of a typed return,
decorators typed `Callable[..., R]`, an unannotated override parameter (the base
method's annotation), local imports, classes nested in functions. A call on an instance
of a base of the target's class is `This` (virtual dispatch); an untyped receiver is
`Possible`. A value stored (attribute or subscript assignment, a class attribute, a
comparison) is marked `stored`.

| click, site F1 vs the runtime key | plain refs | `--at` | `--at` + possible | recall | callers F1 |
| --- | --- | --- | --- | --- | --- |
| tune (25), first score | 0.809 | 0.835 | | 0.890 | |
| tune, final | 0.809 | **0.919** | 0.901 | 1.000 | 0.888 |
| held (35), **blind first score** | 0.809 | 0.864 | | **0.880** | |
| held, after general fixes | 0.809 | **0.928** | 0.931 | 0.966 | 0.787 |

- **The L2 gate failed on its blind first score** (recall 0.880 < 0.95). The fixes
  after it were general (decorator-passed first parameters, inherited parameter
  annotations, nested classes), not per probe; held then reached 0.966.
- Hand check: held has only 16 `This` lines outside the key, not 20. All 16 are real
  uses (calls, values passed or returned, a decorator, `super()` calls).
- Misses left: `sys.stdout.fileno()` (a runtime stream swap), callbacks typed only
  through `callback=`.
- Callers F1 is low because the key names a function nested in a test (`cli`); `in`
  names the test around it (the L1 rule).
- 2 possible lines on held, 7 on tune.

### L3: the tests walk (`walk_depth` 14 for Python)

`Spec::walk_depth` (default 8: Rust, Go and TypeScript unchanged) is 14 for Python:
click goes test → `invoke` → `main` → `make_context` → `parse_args` → … `Spec::implicit_words`
lets a dunder target take lines that run it without its name: `__iter__` from `for`,
`list(…)`, `tuple(…)`, `sorted(…)`; `__enter__` / `__exit__` from `with`.

| click walk | recall | F1 | likely-first F1 |
| --- | --- | --- | --- |
| tune (24), depth 8 | 0.700 | 0.542 | |
| tune, property fix + depth 14 | 0.848 | 0.601 | 0.500 |
| held (33), **blind first score** | **0.808** | 0.562 | 0.463 |
| tune, + implicit dunder callers | 0.858 | 0.597 | 0.496 |
| held, + implicit dunder callers | 0.871 | 0.604 | 0.504 |

- **The L3 gate (≥ 0.90) failed**, on the blind first score (0.808) and after the
  fix (0.871).
- Held misses: monkeypatched functions (`termui._getchar = …`), `__call__`
  (`self.type(value, …)` → `ParamType.__call__` → `convert`), untyped helper
  parameters (`_exit_code(cli, …)` → `cli.main`), `pytest.param(fn)` values, `__del__`,
  `sys.stdout.fileno()`.
- Low precision: every walk through `Command.main` lists about 370 tests.

### Live: Sonnet 5.5, tests sessions (click held, 2 × 8 questions), 6 trials per arm

Prompt: "… List each test function (a `def test_…` function, or a `test_…` method of a
`Test…` class; a parametrized test counts once) by the line of its `def`". Graded by
`session_bench.grade_py_tests`: a decorator line counts as its `def`; a line inside a
test, or in a function nested in it, counts as that test (checked on every line of the
494 key tests: 6,463 of 6,463). Probes with more than 60 key tests are left out
(`--max-tests 60`). Arm L loads `plugins/lsp-py` (pyright 1.1.414, installed in
`/scratch/cache/npm-py`). Cost is API-equivalent (Max plan).

| Round | Arm | Cost vs A (median) | Accuracy | Session 1 | Session 2 |
| --- | --- | --- | --- | --- | --- |
| 1 | A | 1.00× | 0.924 | $0.493, 0.921 | $0.811, 0.928 |
| 1 | L | 0.95× | 0.940 | $0.490, 0.952 | $0.737, 0.928 |
| 1 | S | 1.01× | 0.966 | $0.529, 0.943 | $0.774, 0.989 |
| 2 | A | 1.00× | 0.946 | $0.490, 0.948 | $0.858, 0.944 |
| 2 | L | 1.01× | 0.954 | $0.498, 0.957 | $0.857, 0.952 |
| 2 | S | **0.88×** | **0.973** | $0.392, 0.956 | $0.821, 0.990 |

- **D5 not met in either round.** Round 1: +0.042 accuracy at 1.01×. Round 2: +0.027
  at 0.88× (D5 needs ≤ 0.85× at equal accuracy, or +0.05 at ≤ 1.0×).
- Round 1 → 2 changed one rule (`built_with` in `py.rs`): a call on a base runs a
  subclass's override only when the subclass is in the base's top folder or a test
  file. In round 1 the first question (`find_object`, key 5) walked to 369 tests
  through `examples/aliases`' `AliasedGroup.get_command`; S then used Reflex on few
  later questions of that session (0–3 calls each). In round 2 it walks to the 5 key
  tests, and S used the walk on 15 of 16 questions. Walk held F1 0.604 → 0.633; L2
  and walk recall unchanged.
- S wins on `pass_obj` (1.00 vs A 0.50–0.58, both rounds) and costs less on most
  questions. It costs more on three hubs with value guards: `indentation` (369 tests;
  it runs under `if text` on a `--help` call), `split_arg_string` (337; `if
  instruction`, the completion env var), `stop` (333; `if cap_out is not None …`).
  Python has no setting check (`unset`) to narrow these. (2026-12-18: it has one now,
  and it leaves these three as they were; see "The setting check in Python".)
- `fileno` scores 0.80 in every arm (the walk finds 0: a runtime stream swap).
- Arm L never called the LSP tool (0 calls in 24 sessions), as on Rust, Go and TS.
- A's own cost moved 0.707 → 0.621 between rounds: run-to-run noise is about 10 %.

### Rust, Go and TypeScript unchanged

- Byte gate (938 Rust runs, binary with `walk_depth` and `implicit_words`): 0 differ.
  The later `built_with` rule is in `py.rs` only.
- Time, sequential, step 4 and step 5 binaries taking turns per question: delta 29
  questions 99.6 s → 94.4 s (−5.2 %), tokio 17 questions 474.8 s → 475.5 s (+0.1 %).
- Re-scored, as in steps 3–4: fzf walk tune 1.000 / 0.748, held 1.000 / 0.834; gin
  0.982 / 0.806; hono tune 0.843 / 0.783, held 0.872 / 0.741 (recall / F1). `--at`
  held: fzf 1.000, gin 1.000, hono 0.965 (site F1).
- Full suite: 1,582 passed, 0 failed (`test_is_git_repo` skipped).

## Step 6a: Java L2 and L3 (started 2026-11-25, 2.3.1 dev)

### Corpus and keys (`ml_keys.py`, 2026-11-25)

- **jsoup** `jsoup-1.24.1` (`5e3c2843106967cba8ac1b12e6f821518fb2f5d2`): 31.5k lines of
  `src/main/java` (102 files), 34k of tests, 2,631 JUnit 5 unit tests (`mvn test`, 30 s).
  JDK 21 and Maven 3.10.0 from nixpkgs (`/scratch/cache/jdk21`, `/scratch/cache/maven`).
  The `java11` overlays (the HTTP client) are out of scope and don't-care.
- **Callers keys** (`tasks/ml_callers_keys_jsoup.json`): `ml/JavaUses.java` runs javac
  (`analyze`) over main and test code and resolves every call and method reference.
  A call resolved to a method the key's method overrides (a call on a base type) is a
  `dispatch_site`: don't-care, since it may run it. 150 keys, 142 with 1–25 sites
  (66 tune, 76 held). Hand check of 3 keys against grep: every line right.
- **Tests keys** (`tasks/ml_tests_keys_jsoup.json`): a marker at the start of the
  method body; an auto-detected JUnit extension (`ml/RfxProbe.java`) names the
  running test (`Class#method`, its `@BeforeEach` included). A test is the line of its
  method name.

### Gates, stated before the Java spec exists (2026-11-25)

- Baseline: plain `refs` site F1 **0.899** tune, **0.885** held; `--at` errors on all.
- **L2 (held, scored once, blind):** `--at` site F1 ≥ **0.95** and recall ≥ **0.95**
  (Go reached 1.000, TypeScript 0.965); above plain refs.
- **L3 (held, blind first score reported):** walk recall ≥ **0.95** (the step 3 gate;
  Java has written types, as Go does).
- **Live (deciding):** a Sonnet 5.5 round S vs A and L (jdtls) meets D5.

### L2 result (`src/bind/java.rs`, 2026-11-25, 2.3.1 dev)

| half | keys | plain F1 | `--at` F1 | `--at` recall | callers |
| --- | --- | --- | --- | --- | --- |
| tune, first build | 66 | 0.899 | 0.969 | 0.961 | 0.966 |
| tune, tuned | 66 | 0.899 | **1.000** | 1.000 | 0.988 |
| held, **blind first** | 76 | 0.885 | **0.989** | **0.982** | 0.986 |
| held, after fixes (not blind) | 76 | 0.885 | 1.000 | 1.000 | 0.996 |

Gate met on the blind score (≥ 0.95 both). What the tune half needed: a static import
of a field (`BufferPool`) and of a nested class; type arguments carried through project
superclasses (`Elements extends Nodes<Element>`, `Nodes<T> extends ArrayList<T>`, so
`ps.get(0)` is an `Element`); member types inherited from an interface (`Method` of
`Connection`); type-parameter bounds (`T extends Node`); a lambda's parameter from the
project method's parameter type (`Consumer<HtmlTreeBuilder>`). Held misses after the
blind score: a lambda typed by its declared target (`List<Function<Element,
Elements>> fs = Arrays.asList(el -> …)`), and a 25-call builder chain past the depth
limit (12 → 48). Go, TS and Python `--at` scores unchanged with the new binary.

### L3 result (the tests walk on Java, 2026-11-26, 2.3.1 dev)

Walk recall / F1 per half (`score_ml_walk.py --keys tasks/ml_tests_keys_jsoup.json
--max-tests 60`); "≤ 60" is the probes a session asks about.

| build | tune (41) | tune ≤ 60 (21) | held (52) | held ≤ 60 (25) | max |
| --- | --- | --- | --- | --- | --- |
| first build | 0.558 / 0.418 | | | | |
| + overloads by argument type | 0.678 / 0.435 | | | | 46.2 s |
| + hub on distinct unseen callers | 0.796 / 0.526 | 0.820 / 0.555 | | | 26.9 s |
| + depth 12 | 0.932 / 0.535 | 0.961 / 0.590 | | | 24.7 s |
| + `toPath()`, qualified types, most specific overload | 0.936 / 0.537 | 0.961 / 0.591 | | | 24.9 s |
| + 900 functions | 0.973 / 0.534 | 0.970 / 0.591 | | | 43.4 s |
| + cached trees, member index | 0.973 / 0.534 | 0.970 / 0.591 | **0.979 / 0.501** (blind first) | 0.992 / 0.656 | 14.5 s |

Gate met on the blind held score (recall ≥ 0.95). What the tune half needed:
- **Overloads.** `select(String)` beside `select(Evaluator)`: one argument each, so
  every `html.select("…")` was Possible. `fit` keeps the overloads whose parameters the
  argument types fit, then Java's most specific one (`fromJsoup(Document)` beside
  `fromJsoup(Element)`). `fits`: library types by name (`ByteArrayInputStream` →
  `InputStream`), `String` only to `CharSequence` and the like; `x.toPath()` is a `Path`.
- **Hub rule (`Spec::hub_by_callers`, Java only):** a function is a hub past 40
  distinct non-test callers the walk has not seen, not 40 uses. `HtmlTreeBuilder.process`
  has 46 uses from 24 callers, most of them the state methods the walk came through; as
  a hub it cut every path to `Jsoup.parse`. For every language it left the Go, TS and
  Python scores unchanged but changed 36 of 938 Rust byte-gate walks (tokio
  `with_current`: one hub fewer, 127 → 124 tests), so the others keep the use count.
- **Depth 12, 900 functions (`Spec::walk_depth`, `Spec::walk_functions`, Java only).**
  `Jsoup.parse` reaches a tree-builder state through about 10 calls; a call on a base
  type reaches every override, and 24 of 41 tune walks passed 300 functions.
- **A project test annotation** (`@MultiLocaleTest`, which carries
  `@ParameterizedTest`): any annotation whose name ends in `Test` marks a test.
- **Time.** Half the time was `table::enclosing_fns` parsing each file again; Java now
  passes its cached trees (`Table::enclosing_fn`). A per-class member index
  (`JFile::member_names`) and a one-pass line start did the rest: 40.0 s → 13.3 s on
  `ensureAttributes` (699 functions), output byte-identical.
- **Left:** `Dataset.entrySet` (called only by the JDK's `AbstractMap`); low precision
  through `Evaluator.matches` and the token states (a probe with 27 tests lists 1,000+).

### Live: Sonnet 5.5, tests sessions (jsoup held, 2 × 8 questions), 6 trials per arm

Prompt kind: "List each test function (a `@Test` method, or `@ParameterizedTest` and the
like; one in a `@Nested` class too) by the line of its name". Graded by
`session_bench.grade_java_tests`: an annotation line counts as the method below it; a
line inside a method (a lambda or local class in it too) counts as the outermost
method. Probes with more than 60 key tests are left out. Arm L loads
`plugins/lsp-java` (JDT.LS 1.63.0; the wrapper `bin/jdtls` runs it on JDK 25 with
Maven offline). Cost is API-equivalent (Max plan). Binary: `rfx-step6c` (2026-11-26).

| Round | Arm | Cost vs A (median) | Accuracy | Mean cost per session |
| --- | --- | --- | --- | --- |
| 1 | A | 1.00× | 0.940 | $1.176 |
| 1 | L | 1.03× | 0.941 | $1.178 |
| 1 | S | 0.91× | 0.968 | $0.963 |
| 2 | A | 1.00× | 0.952 | $1.326 |
| 2 | L | 0.82× | 0.935 | $1.134 |
| 2 | S | 0.78× | 0.965 | $0.929 |
| **pooled (12)** | A | 1.00× | 0.946 | $1.313 |
| **pooled (12)** | L | 0.87× | 0.938 | $1.142 |
| **pooled (12)** | S | **0.83×** | **0.967** | $0.929 |

- **D5 met on the pooled 12 trials** (≤ 0.85× at equal or better accuracy), not in
  round 1 alone (0.91×). The two rounds ran the same binary and questions: round 2 is
  a repeat for noise. A's own cost moved $1.176 → $1.326 (+13 %).
- S wins on session 1: cheaper on 8 of 8 questions, as accurate or more on 7
  (`addProtocols` $0.038 vs $0.130, `isComplete` $0.065 vs $0.201; `createBogusCommentPending`
  0.85 vs 0.87). On session 2 it is level or
  slightly dearer: `removeFromStack` (50 tests; S $0.505, A $0.488), `setKey`,
  `usingRe2j`, `sameOrigin`. Their walks list 118–1,655 tests, as the target runs only
  for some input (`</form>`, misnested tags, SVG attribute names), and S filters them
  by reading the tests.
- Arm L never called the LSP tool (0 calls in 24 sessions), as in every language.
- Not tuned (held questions): a guard that tests a constant array of tag names
  (`inSorted(name, InBodyStartToHead)`) could add the array's strings to `likely`.

## Step 6b: Kotlin L2 and L3 (started 2026-11-26, 2.3.1 dev)

### Corpus and keys (`ml_keys.py`, 2026-11-26)

- **kotlinpoet** `2.4.0` (`97e504bbcece8100b653c5d7d7cd1bba0a55b0b3`): Kotlin
  Multiplatform, the JVM target only. 9.0k lines of main code (`commonMain` +
  `jvmMain`, 40 files), 21.8k of tests (`jvmTest`), 1,006 JUnit 4 tests (11.6 s; 74 s
  with a cold compile). Gradle 9.7.1 (the wrapper), JDK 21, Kotlin 2.4.20. The JS and
  Wasm sources, the two Java test files and the `interop/` modules are don't-care.
- **Candidates:** the usual rule (5–30 whole-word uses in 2+ files) but a name may be
  defined up to 6 times (`max_defs`): kotlinpoet's builders repeat names
  (`addModifiers` in each `Builder`), and "defined once" left 42 candidates; with 6,
  141. Left out: `override` (its calls on the library base type are not the compiler's
  uses of it), `operator` (it runs without its name), `expect` / `actual`, local and
  already `@Deprecated` functions. 445 of the 641 functions have an `= expr` body.
- **Definitions** (`ml/KtDefs.java`): the Kotlin compiler's own parser (PSI, from
  `kotlin-compiler-embeddable` 2.4.20), never Reflex's grammar.
- **Callers keys** (`tasks/ml_callers_keys_kotlinpoet.json`): every candidate is
  marked `@kotlin.Deprecated("rfxkey:N")` and the main and test sources compile once
  (init script `rfx-init.gradle` turns `allWarningsAsErrors` off); each deprecation
  warning is a use the compiler resolved to that function. The caller is the named
  function around it, else the named class or object (JavaUses' rule; `KtDefs
  callers`). A use inside another marked function is still reported (48 such sites).
  141 keys, 126 with 1–25 sites (64 tune, 62 held). Hand check of 5 keys against
  `rg -w`: no line in the key alone; every `rg`-only line is a same-name property,
  parameter or string, a definition, an import, a test of the same name, or another
  overload or extension receiver (`delegate(CodeBlock)`, `KClass<*>.plusParameter`).
- **Tests keys** (`tasks/ml_tests_keys_kotlinpoet.json`): one test run marks every
  candidate at once (`rfxprobe.rfxHit("N")` at the start of the body; an `= expr`
  body becomes `= rfxHit("N").let { _ -> expr }`). The init script runs the JUnit 4
  tests on the JUnit Platform (vintage engine 5.13.4), so that a launcher listener
  names the running test (`Class#method`). A test is the line of its `fun` name; an
  inherited test is the line in the one file that defines it; Java tests are left out
  (`java_tests`). 129 probes with tests, 100 with ≤ 60 (50 tune, 50 held); none
  unlocated. Both keys in 1.5 minutes.
- **Arm L:** JetBrains kotlin-lsp 271.2085.0 (the standalone Linux archive,
  `plugins/lsp-kotlin`). It answered references to `useSiteTarget` after 50 s: the
  key's 11 sites and the `interop/` uses.

### Gates, stated before the Kotlin spec exists (2026-11-26)

- Baseline: plain `refs` site F1 **0.580** tune, **0.604** held (jsoup 0.899 / 0.885:
  the repeated names); `--at` errors on all.
- **L2 (held, scored once, blind):** `--at` site F1 ≥ **0.95** and recall ≥ **0.95**;
  above plain refs.
- **L3 (held, blind first score reported):** walk recall ≥ **0.95** (Java's gate;
  Kotlin has written types).
- **Live (deciding):** a Sonnet 5.5 round S vs A and L (kotlin-lsp) meets D5.

### Results (2026-11-26, 2.3.1 dev, `src/bind/kotlin.rs`)

| half | plain F1 | `--at` F1 | +poss | recall | callers | possible lines | errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tune (64 keys; first 0.917 / recall 0.907) | 0.580 | 1.000 | 1.000 | 1.000 | 0.988 | 0 | 0 |
| **held (62 keys, blind, once)** | 0.604 | **0.995** | 0.979 | **0.991** | 0.979 | 23 | 0 |

| walk | probes | recall | F1 | likely-first F1 | slowest |
| --- | --- | --- | --- | --- | --- |
| tune, ≤ 60 tests (first 0.940 / 0.777) | 50 | 0.990 | 0.791 | 0.818 | 4.6 s |
| tune, all | 65 | 0.960 | 0.738 | 0.687 | |
| **held, ≤ 60 tests (blind, once)** | 50 | **0.972** | 0.925 | 0.924 | 4.6 s |
| held, all | 64 | 0.977 | 0.878 | 0.765 | |

**L2 and L3 gates met.** What the spec reads:
- Declared and inferred types: `val x = f()`, `lazy { }`, lambda parameters and `it`
  (scope functions, `map`/`forEach` element types), destructuring (`Pair`, `Entry`,
  `Triple`, `KTypeProjection`), smart casts (`is`, `!= null`), `kotlin.reflect`
  (`typeOf<T>()`, `KParameter.type`).
- Lookup: a member wins over an extension; extensions by receiver (most specific
  wins); overloads by argument count and types, named arguments, a `vararg` given an
  array (`parameters = arrayOf(x)`), trailing lambdas; Kotlin prefers the overload
  that needs no default. Constructor parameters are visible only in property
  initializers, `init` blocks and supertype arguments.
- Grammar quirks (tree-sitter-kotlin-ng): `f(x) { }` is a call of a call; a prefix
  operator binds to the first primary (`!x.m()` = `(!x).m()`); `class B` + newline +
  `internal constructor` is rewritten before parsing (`parsers::kotlin::grammar_text`).
- L3: JUnit hooks (`@BeforeEach`, `@Before`, …) run for each test of their class;
  guards from `if`/`when`/`?:`/`&&`, early exits (`return`, `require`, `check`,
  `val y = x ?: return`).
- Walk time: one `Cx` (parsed files, types, resolutions, callers) kept per process and
  root; its files' (size, mtime) are rechecked at most once per second, as the
  freshness memo. `nestedClass` (212 functions, 748 tests): 26.3 s → 4.4 s.
- Held misses, not tuned: `deepEquals` (tests reach it only through `==`, recall 0);
  `addFileComment` (2 of `TaggableTest`); L2 `escapeIfNecessary`, `isOneOf`,
  `joinToCode`, `addFileComment`.
- Precision limit: a `CodeWriter` internal reaches every test (871 listed, 2–33 run).

### Live: Sonnet 5.5, tests sessions (kotlinpoet held, 2 × 8 questions), 6 trials per arm

Prompt kind: "List each test function (a `@Test` function, or `@ParameterizedTest` and
the like; one in a nested class too) by the line of its `fun`". Graded by
`session_bench.grade_java_tests` with `KOTLIN_FUN` / `KOTLIN_CLASS` (all 882 key test
lines match the header rule). Probes with more than 60 key tests are left out. Arm L
loads `plugins/lsp-kotlin` (kotlin-lsp 271.2085.0 on JDK 21). Cost is API-equivalent
(Max plan). Binary: `rfx-step6k` (2026-11-26). Before the round: Rust byte gate 0 of
938 differ; fzf, gin, hono, click, jsoup `--at` and walk scores identical to
`rfx-step6c`; 1,594 tests pass.

| Round | Arm | Cost vs A (median) | Accuracy | Mean cost per session |
| --- | --- | --- | --- | --- |
| 1 | A | 1.00× | 0.983 | $0.557 |
| 1 | L | 1.06× | 0.970 | $0.531 |
| 1 | S | 1.03× | 0.973 | $0.552 |
| 2 | A | 1.00× | 0.979 | $0.533 |
| 2 | L | 1.07× | 0.961 | $0.511 |
| 2 | S | 0.86× | 0.979 | $0.502 |
| **pooled (12)** | A | 1.00× | 0.981 | |
| **pooled (12)** | L | 1.07× | 0.965 | |
| **pooled (12)** | S | **0.98×** | **0.976** | |
| 3 (sessions 3–4) | A | 1.00× | 0.988 | $0.414 |
| 3 (sessions 3–4) | L | 0.90× | 0.989 | $0.399 |
| 3 (sessions 3–4) | S | 0.61× | 0.986 | $0.282 |
| **pooled (36, 4 sessions)** | A | 1.00× | 0.983 | $0.485 |
| **pooled (36, 4 sessions)** | L | 1.00× | 0.973 | $0.480 |
| **pooled (36, 4 sessions)** | S | **0.80×** | **0.979** | $0.377 |

- **D5 not met** (≤ 0.85× at equal or better accuracy, or +0.05 accuracy at ≤ 1.0×).
  Rounds 1–2: S is at parity: session 1 $0.336 vs A $0.351 (0.996 both), session 2
  $0.789 vs $0.787 (0.956 vs 0.967). Pooled over 4 sessions S passes the cost bar
  (0.80×) and misses the accuracy bar by 0.004.
- Round 3 (2026-11-26, held sessions 3–4, 16 questions no round had used, binary
  `rfx-step6l`): session 4 is 1.000 for every arm, S $0.182 vs A $0.265. In session 3
  S wins `deepEquals` (0.894 vs 0.819) and `jvmStatic` (1.000 vs 0.981) and loses
  only `funInterfaceBuilder` (0.889 vs 1.000): the probe is the `ClassName` overload
  (TypeSpec.kt:1043); the walk answers its 2 tests, and in 2 of 6 trials the agent
  added 2 tests that call the `String` overload (`funInterfaceBuilder("Taco")`).
  The key is right (a runtime probe). An agent error against a right tool answer.
- `rfx-step6l` changes no walk answer on the 16 round-3 questions (none lists more than
  50 tests, so `likely` is off): round 3 measures the step 6b walk.
- **`likely` words, Kotlin (2026-11-26, 2.3.1 dev, tuned on the tune half):** three
  Spec hooks, defaults = the old words (Rust byte gate 0 of 938 differ):
  `type_words` (Kotlin: the type only when it is a top-level class of the project;
  not `Builder`, `Companion`, `String`, and no snake_case form), `guard_stop_words`
  (Kotlin keywords and standard calls: `when`, `null`, `isNotEmpty`, `keys`, …),
  `guard_owner_words` (a guard that holds for a property's default value,
  `if (operator == null)` in `MemberName.emit`, adds the class; one that needs a value
  set, `if (contextParameters.isNotEmpty())`, does not: with it `emitContextParameters`
  marked 41 tests for 5). Tune (≤ 60 tests): likely-first F1 0.818 → 0.864, recall
  0.990 unchanged (`useSiteTarget` 0.03 → 0.77, `lookupName` 0.10 → 0.87,
  `escapeAsAlias` 0.03 → 0.46). Held, blind: unchanged (recall 0.972, F1 0.925,
  likely 0.924; `replaceAll` still 0.05).
- **Tried on paper, not built:** for a guard on a parameter (`if (inline)`), the words
  of the callers that pass the value. The callers that pass `inline = true` are
  `CodeWriter.emitLiteral` (CodeWriter.kt:419), `AnnotationSpec.toString` and `TypeSpec`
  (201, 222); for `includeKdocTags = true`, `CodeWriter` and `FunSpec`. Almost every
  kotlinpoet test names those classes, so the words would mark most tests.
- Grep is strong here: A spends $0.53 per 8 questions (jsoup: $1.31) at 0.981.
  kotlinpoet's tests name the builder functions they call, so `grep` + reading finds
  them. The headroom is cost only.
- Where S loses (held, not tuned): `replaceAll` (24 key tests). The walk lists 911;
  the guard `if (inline)` reads a parameter of `emit` that its callers set
  (`emitAnnotations(inline = true)`), so `likely` gets no guard word, and S filters by
  reading tests (about 20 grep/sed calls).
- Arm L never called the LSP tool (0 calls in 48 sessions).

## Step 6c: C# L2 and L3 (started 2026-11-26, 2.3.1 dev)

### Corpus and keys (`ml_keys.py`, `ml/cskeys`, 2026-11-26)

- **yamldotnet** `v18.1.0` (`748334a8fa7c227740018b284b71ad95cc6b7fc7`): the `net10.0`
  target only. 30.4k lines of main code (`YamlDotNet/`: `Core` 11.9k, `Serialization`
  14.3k, `RepresentationModel` 2.5k), 14.6k of tests (`YamlDotNet.Test`), 525 xUnit 2.9
  test methods (437 `[Fact]`, 88 `[Theory]`; 969 cases, 2 s warm). The 2
  `ConformsWithYamlSpec` theories need the `yaml-test-suite` submodule (don't-care, like
  marked's spec runner). Samples, benchmarks, the analyzer and the F# / AoT test
  projects are don't-care. .NET 10 SDK 10.0.403 (nixpkgs `dotnet-sdk_10`; the system
  SDK 8 cannot build the `net10.0` targets).
- **Rejected:** FluentValidation 12.2.0 (13.3k lines, 888 tests, 3 s): its tests name
  the fluent rules they call (`RuleFor(x => x.Name).NotEmpty()`), as kotlinpoet's do;
  YamlDotNet's tests reach the scanner, parser and emitter through `Serializer` and
  `Deserializer`, as jsoup's reach its tree builder.
- **Definitions, uses, test methods** (`ml/cskeys`, Roslyn 5.0.0): each project's own
  MSBuild inputs (`-getItem:Compile/ReferencePath/Analyzer`, defines, the signing key:
  `InternalsVisibleTo` names a public key), the corpus's source generator run. Neither
  compilation has an error. 1,143 methods.
- **Candidates:** the usual rule (5–30 whole-word uses in 2+ files), a name defined up to
  6 times (Kotlin's rule: `WithTypeInspector`, `Emit` overloads). Left out: `override`,
  explicit interface members, no body (abstract, extern, partial), `[Obsolete]`. 233.
- **Callers keys** (`tasks/ml_callers_keys_yamldotnet.json`): every simple name the
  compiler binds to the method (a call, a method group; an extension method by its
  `ReducedFrom`); a name bound to an interface member or base method the method
  implements is a `dispatch_site` (don't-care, as Java). Not an `[Obsolete]` compile:
  C# reports no obsolete use inside an obsolete member. Caller: the named member around
  the use (a constructor by its type's name, an accessor by its property's), else the
  type. 143 keys with 1–25 sites (66 tune, 77 held), 9 with dispatch sites. Hand check
  of 5 keys against `rg -w`: no key line missing from `rg`; every `rg`-only line is a
  definition, another overload (`SerializerBuilder.WithMaximumRecursion`,
  `BuildComponentList` by generic arity) or an interface call (dispatch).
- **Tests keys** (`tasks/ml_tests_keys_yamldotnet.json`): one marked run (8 s):
  `global::RfxProbe.Hit("N");` after the body's `{`; an `=> expr;` body becomes a block.
  An assembly-wide `BeforeAfterTestAttribute` names the running test; tests run one at
  a time (`xUnit.ParallelizeTestCollections=false`); a hit under a test class's
  constructor counts for the next test. Style rules are off for that build (a marker
  breaks IDE0055, an error there). 139 probes with tests, 77 with ≤ 60 (31 tune, 46
  held); none unlocated. Hand check: 5 of 6 "no test" methods are not named in the
  tests; the sixth is the `StaticSerializerBuilder` overload of a method the tests call
  on `SerializerBuilder`.

### Gates, stated before the C# spec exists (2026-11-26)

- Baseline: plain `refs` site F1 **0.541** tune, **0.527** held; `--at` errors on all.
- **L2 (held, scored once, blind):** `--at` site F1 ≥ **0.95** and recall ≥ **0.95**;
  above plain refs.
- **L3 (held, blind first score reported):** walk recall ≥ **0.95** (Java's gate; C#
  has written types).
- **Live (deciding):** a Sonnet 5.5 round S vs A and L (a C# language server) meets D5.

### Results: the C# spec (`src/bind/csharp.rs`, `rfx-step6m`, 2026-11-26, 2.3.1 dev)

| Score | Tune, first pass | Tune, final | Held (blind, once) |
| --- | --- | --- | --- |
| `--at` site F1 (plain refs) | 0.928 (0.541) | **1.000** (0.541) | **0.970** (0.527) |
| `--at` recall | 0.929 | 1.000 | **0.968** |
| callers | 0.926 | 0.998 | 0.970 |
| possible lines | 23 | 14 | 21 |
| walk recall, ≤ 60 tests | 0.711 | 0.968 | **0.960** (46 probes) |
| walk F1, ≤ 60 tests | 0.531 | 0.593 | 0.552 |
| walk likely-first F1, ≤ 60 | 0.563 | 0.630 | 0.579 |
| walk recall, all probes | 0.622 | 0.941 | 0.961 (76 probes) |
| slowest walk | 2.9 s | 3.5 s | 9.0 s |

**L2 and L3 gates met on held.** Before the live round: Rust byte gate 0 of 938 differ;
jsoup and kotlinpoet tune `--at` and walk scores equal to `rfx-step6l`; 1,600 tests pass;
5 C# unit tests.

What the spec reads:
- Scope: the namespace, `using` / alias / `using static` lines (inside `#if` too).
- Types: classes, structs, interfaces, records, enums; nested, `partial`, generic.
  Type arguments carry through base types (`DeserializerBuilder` →
  `BuilderSkeleton<DeserializerBuilder>`).
- Receivers: locals, fields, properties, parameters, `this`, `base`, lambda
  parameters, a call's result, `out var` (`TryGetValue`).
- Overloads: argument count, named arguments, `params`, type-argument count, the most
  specific types; a lambda must match the delegate's arity. Unwritten type arguments
  are inferred from an extension's receiver and from lambda results.
- Extensions: by receiver type, with a small table of .NET bases (`FieldInfo` →
  `MemberInfo`, `StringReader` → `TextReader`). A value of type `object` fits no
  narrower parameter (a unit test caught it matching every one).
- A call through an interface or base type: `possible` + dispatch, when the method found
  has the target's parameters.
- Tests: `[Fact]`, `[Theory]` (and `[Test]` and the like); a test class's constructor is
  a hook that runs for each of its tests. Guards: `if`, `ThrowIf*`; likely words from
  project types.

Known tune misses (not fixed):
- `CombineHashCodes`: 0 of 35. Only `GetHashCode` calls it, and the runtime calls that
  (dictionary keys); no static call to follow.
- `ParseNode` / `Load` (`YamlMappingNode`): the path runs through an explicit
  `IYamlConvertible.Read`; the walk does not reach back to `Deserializer.Deserialize`.
- Low precision on small probes: interface dispatch (`INodeDeserializer.Deserialize`,
  `ITypeInspector.GetProperties`) adds about 200 tests (`ExecuteOnDeserialized`: 2 wanted,
  220 answered). `likely` seldom helps: few guard words.

### Live: Sonnet 5.5, tests sessions (yamldotnet held, 2 × 8 questions), 6 trials per arm

Prompt kind: "List each test function (a `[Fact]` or `[Theory]` method; a theory counts
once) by the line of its name". Graded by `session_bench.grade_java_tests` with
`CS_METHOD` / `CS_CLASS` and `[` as the attribute mark (all 469 key test lines match the
header rule). Probes with more than 60 key tests are left out. Arm L loads
`plugins/lsp-csharp` (csharp-ls 0.28.0 on the .NET 10 SDK; it found the key's 3 sites
for `WithMaximumRecursion` in 6.1 s, in a copied tree too). Cost is API-equivalent (Max
plan). Binary: `rfx-step6m` (2026-11-26, 23:26–23:44 EST).

| Round | Arm | Cost vs A (median) | Accuracy | Mean cost per session |
| --- | --- | --- | --- | --- |
| 1 | A | 1.00× | 0.971 | $1.412 |
| 1 | L | 0.99× | 0.969 | $1.230 |
| 1 | S | **0.86×** | **0.973** | $1.078 |

- **D5 missed by 0.01×** (≤ 0.85× at equal or better accuracy). Per session: S 0.90×
  (session 1), 0.83× (session 2) of A's median cost.
- Arm L made 0 LSP calls (as in the Kotlin rounds); arm S ran `rfx refs … --at … --tests`
  on almost every question (92 walk calls in 12 sessions) and still grep 19 times.
- The costly questions cost every arm the same: `GetValueType` (~$0.55), `FormatNumber`
  (37 tests), `DeserializeHelper` (35 tests).
- S's one loss: `SkipThisAndNestedEvents` (32 tests), S 0.80, A 0.89. The walk lists all
  32 among 220: calls through `INodeDeserializer.Deserialize` reach most deserializer
  tests. The tune half shows the same precision miss (`ExecuteOnDeserialized`: 2 wanted,
  220 listed). Not tuned on these held questions.

### The interface-dispatch rule (`rfx-step6n`, 2026-11-27, 2.3.1 dev; uncommitted)

Diagnosis (tune, 63 probes): of 5,299 extra tests, calls through an interface or base
type cause 4,501 (≤ 60 tests: 3,117 of 3,188). Rule: such a call runs the target only
for a runtime type that inherits it (the target's type when concrete, each concrete
project type below it with no closer redeclaration). A type a constructor or field
initializer creates, through any chain of creating methods, is a **default**: no limit.
Else a test must name one of the types or a member that creates them (in the test, a
function above the call on the walk, or the test class's setup); a test with no such path
goes to `unset` ("calls X through an interface or base type"). Spec hooks
`dispatch_needs`, `bodies_name_groups`, `setup_groups` (defaults do nothing).

| Walk | Tune 6m → 6n | Held 6m → 6n (blind, once) |
| --- | --- | --- |
| recall, ≤ 60 | 0.968 → 0.968 | 0.960 → **0.959** |
| F1, ≤ 60 | 0.593 → 0.684 | 0.552 → **0.624** |
| likely-first F1, ≤ 60 | 0.630 → 0.692 | 0.579 → 0.651 |
| recall, all | 0.941 → 0.941 | 0.961 → 0.957 |
| F1, all | 0.703 → 0.750 | 0.682 → 0.724 |
| slowest | 4.4 → 4.6 s | 9.0 → 4.2 s |

`--at` unchanged (tune 1.000, held 0.970). Rust byte gate 0 of 938; jsoup and kotlinpoet
equal to `rfx-step6m`; 1,601 tests pass. On round 1's 16 questions it changes one walk
(`Reset`: 220 → 11 listed, 9 wanted).

### Live round 2: held sessions 3–4 (16 new questions), `rfx-step6n`, 6 trials per arm (2026-11-27, 02:00–02:19 EST)

| Round | Arm | Cost vs A (median) | Accuracy | Mean cost per session |
| --- | --- | --- | --- | --- |
| 2 | A | 1.00× | 0.925 | $1.471 |
| 2 | L | 1.02× | 0.937 | $1.459 |
| 2 | S | **0.65×** | **0.895** | $0.937 |
| pooled 1–2 | A | 1.00× | 0.948 | |
| pooled 1–2 | L | 0.99× | 0.953 | |
| pooled 1–2 | S | **0.80×** | **0.934** | |

- **D5 not met** (pooled: 0.80× at −0.014 accuracy; round 2 alone −0.030).
- S's whole loss is trials that answer with the walk's full list. `StartsWith` (11
  wanted, walk 197), `VisitSequenceEnd` (26 / 169), `BaseType` (1 / 315), `GetDefault`
  (5 / 169), `VisitSequenceStart` (27 / 169): 2 of 6 trials (3 of 6 on
  `VisitSequenceStart`) pass the list through; the rest filter it to within 1–2 tests,
  near 1.0, cheaper than A. The walk has every wanted test (recall 1.0 on all five).
- The calls there go through visitor and inspector interfaces whose types the default
  builders create, so the new rule (defaults: no limit) does not cut them. Not tuned on
  these held questions.
- Arm L: 0 LSP calls again.
- Decision (2026-11-27): commit the rule and move on; C# is recorded as D5 not met.
  Not tried: a separate group, after the direct tests, for the tests only a
  default-built interface reaches.

### Round 3 losses: four binder fixes (`rfx-step6i`, 2026-11-30, 2.3.1 dev; not blind)

Round 3's costliest S losses (yamldotnet held sessions 5–6) were walk misses:
`TryAdd` (S 0.84 vs A 0.96, $0.128 vs $0.099; walk recall 0.14) and `CombineHashCodes`
(walk lists 0 tests; S $0.320 vs A $0.231). Found on held questions, so the held scores
below are **not blind**. Each fix is a general C# rule:

1. A dotted type name (`Helpers.OrderedDictionary<…>`) resolves in the enclosing
   namespaces and through a `using` alias (`dotted_type`).
2. `foreach` over a generic project collection maps the use's type arguments through its
   bases (`OrderedDictionary<YamlNode, YamlNode>` → `KeyValuePair<YamlNode, YamlNode>`).
   Fix 1 alone lowered held `--at` 0.970 → 0.965 (`entry.Key` became `Object`).
3. A collection initializer (`new T { a, { k, v } }`) calls `T.Add` without naming it
   (`implicit_words("Add") = ["new"]`, `initializer_adds`).
4. An unqualified call in a class with a base type outside the project is `possible`
   only when the target can take it (arity; an extension method counts its `this`) and
   the target's type has that outside base. Else it is another method:
   `TagDirectiveCollection` (a `KeyedCollection`) calls its own `Add(x)`, which made
   `OrderedDictionary.Add` a hub with 24 wrong tests after fix 1.

| score | base `rfx-step6h2` | `rfx-step6i` |
| --- | --- | --- |
| tune `--at` site F1 / recall | 1.000 / 1.000 | 1.000 / 1.000 (possible lines 14 → 10) |
| held `--at` site F1 / recall | 0.970 / 0.968 | **0.974 / 0.974** (possible lines 21 → 17) |
| tune walk recall / F1, ≤ 60 | 0.968 / 0.684 | 0.968 / 0.684 |
| held walk recall / F1, ≤ 60 | 0.959 / 0.624 | **0.977 / 0.622** |
| held likely-first F1, ≤ 60 | 0.651 | 0.653 |

`TryAdd`: recall 0.14 → 1.00 (21 wanted; 258 listed). 8 C# unit tests pass (2 new:
`collection_initializers_call_add`, `foreach_over_a_generic_project_dictionary`).

- **Tried and reverted:** count only real creations in `creators` (`new R`, `R.X`,
  `typeof(R)`; a parameter type creates nothing), and end the chain at a constructor
  that keeps no field of the dispatch type. Tune walk recall (≤ 60) 0.968 → 0.935,
  held 0.977 → 0.967; `OnDeserialization` 19 → 0 tests (`state.Get<AliasState>()`
  creates through a type argument). Precision did not improve.
- **Not decidable by a static rule** (each costs every arm the same, or only S a little):
  `IsOptionType` (39 wanted, 235 listed) runs only for a generic type
  (`t.IsGenericType && IsOptionType(t)`); the `IYamlConvertible.Read` path reaches
  objects `Activator` makes, behind `typeof(IYamlConvertible).IsAssignableFrom(…)`;
  `CombineHashCodes` runs only when a hash container calls a node's `GetHashCode`.
- **No fresh C# questions left.** yamldotnet's 5–30-hit pool is used up. `ml_keys.py
  --hits 31-120` (new) gives 26 candidates and 9 questions with 1–60 tests
  (`tasks/ml_tests_keys_yamldotnet_wide.json`), 6 of them near copies (4
  `WithTypeConverter` overloads, 1-test `Contains` / `TryGetValue`). A fair C# round
  needs a second corpus.

## Step 6d: PHP L2 and L3 (started 2026-11-27, 2.3.1 dev)

### Corpus and keys (`ml_keys.py`, `ml/phpkeys.php`, 2026-11-27)

- **commonmark** (`thephpleague/commonmark` `2.10.10`,
  `3e956235b26ea34ea721a302e27eae9a32cb9ef0`): 21.5k lines of code (`src/`), 19.5k of
  tests (`tests/unit`, `tests/functional`); PHPUnit 13.4.8, 4,712 tests (data sets
  counted) in 2.9 s on PHP 8.5.12. Its functional tests reach the parsers and renderers
  through `CommonMarkConverter` and the spec runners (`AbstractSpecTestCase`), as
  jsoup's reach its tree builder. Don't-care: `tests/phpstan`, `tests/benchmark`,
  `tests/pathological`. The work copy has the Composer dev packages; the trial corpus
  has no `vendor/`. Only this corpus was tried.
- **Definitions, tests** (`ml/phpkeys.php`, nikic/php-parser 5.9.0 from the corpus's
  `vendor/`): 822 functions and methods with a body (constructors left out); `body` is
  the byte after the body's `{`. Test methods: every public method of a concrete
  `TestCase` subclass, inherited ones too, keyed at the line of its name in the class
  that declares it (`testSpecExample` once, in `AbstractSpecTestCase`).
- **Candidates:** 5–30 whole-word uses in 2+ files, a name defined up to 6 times (as
  Kotlin and C#). Left out: a method a parent class declares too (C#'s `override`), magic
  methods (`__*`), `@deprecated`. 246.
- **Callers keys** (`tasks/ml_callers_keys_commonmark.json`): a PHPStan rule
  (`ml/php/RfxCallsRule.php`) names, for each method call, static call and function
  call, the class that declares each method the receiver type can mean (`?Foo` and
  unions per member). A call resolved to an interface or parent method of the same
  name is a `dispatch_site` (don't-care). Caller: the named function around (a closure
  is part of it). 4,276 resolved calls; of 4,350 `->name(` / `::name(` lines that name a
  project method, 253 (5.8 %) stay unresolved: external methods of the same name
  (`Expect::type`, `Data::get`, `Exception::getPrevious`) or untyped values. 195 keys
  with 1–25 sites (101 tune, 94 held), 45 with dispatch sites. Hand check of 5 tune keys
  against `rg -w`: no key line missing from `rg`; every `rg`-only line is a
  definition, a comment, or a call on another class's method of that name.
- **Tests keys** (`tasks/ml_tests_keys_commonmark.json`): one marked run per probe
  (4–6 s). The marker after `{` appends `$GLOBALS['__rfx_test']` once per test; a
  PHPUnit extension sets it from `Test\PreparationStarted` (its `setUp` counts) to
  `Test\Finished`, as `Class::method` (a data set counts as its method). 241 of 246
  probes reach a test (median 15, max 233), 182 with ≤ 60 (93 tune, 89 held); none
  unlocated. The 3 tune "no test" probes (`MemoryLimitedReferenceMap::getIterator`,
  `::contains`, `SpecReader::read`) are not called by any test.
- **Arm L:** intelephense 1.18.5 (`plugins/lsp-php`; Claude Code's official php-lsp
  server). A references query answers in 3.5 s.

### Gates, stated before the PHP spec exists (2026-11-27)

- Baseline (`rfx-step6n`): plain `refs` site F1 **0.724** tune, **0.727** held; `--at`
  errors on all.
- **L2 (held, scored once, blind):** `--at` site F1 ≥ **0.95** and recall ≥ **0.95**;
  above plain refs.
- **L3 (held, blind first score reported):** walk recall (≤ 60 tests) ≥ **0.95**
  (commonmark declares its types: its own PHPStan config runs at level 8).
- **Live (deciding):** a Sonnet 5.5 round S vs A and L (intelephense) meets D5.

### Results: the PHP spec (`src/bind/php.rs`, `rfx-step6o`, 2026-11-28, 2.3.1 dev)

| Score | Tune, final | Held (blind, once) |
| --- | --- | --- |
| `--at` site F1 (plain refs) | **1.000** (0.725) | **0.980** (0.727) |
| `--at` site F1 with `possible` | 0.994 | 0.987 |
| `--at` recall | 1.000 | **0.968** |
| callers | 0.995 | 0.981 |
| possible lines | 6 | 50 |
| walk recall, ≤ 60 tests | 1.000 (93 probes) | **0.994** (89 probes) |
| walk F1, ≤ 60 tests | 0.586 | 0.611 |
| walk likely-first F1, ≤ 60 | 0.589 | 0.627 |
| walk recall, all probes | 0.998 (123 probes) | 0.994 (118 probes) |
| slowest walk | 3.5 s | 1.0 s |

**L2 and L3 gates met on held.** Before the live round: Rust byte gate 0 of 938 differ;
fzf, hono, click, gin, jsoup, kotlinpoet and yamldotnet tune `--at` and walk scores
equal to `rfx-step6n`; 1,610 tests pass (9 PHP unit tests); `cargo fmt` clean, no new
clippy warning. Timing: the byte gate's parallel run said +85.5 % under a load average
of 17–27; 12 Rust walks timed in ABBA pairs gave a median ratio of 0.989 (step6o ÷ step6n).

What the spec reads (`php.rs` module docs):
- Scope: the namespace, `use` / `use function` lines; a function name falls back to the
  global one. Method, function and class names are case-insensitive.
- Receivers: parameter, property and promoted constructor parameter types, PHPDoc
  `@param` / `@var` / `@return` / `@property`, generics (`array<string, Foo>`,
  `iterable<Foo>`, templates), `new Foo`, assignments, return types, `instanceof`
  narrowing, `foreach` elements, `$this`. `?Foo` and unions per member.
- Lookup: the class, its traits, its parents, then its interfaces. `self::`, `parent::`,
  `Foo::` never dispatch; `static::` is a call on `$this`.
- A call through an interface or base type that the target overrides: `possible` +
  dispatch (the C# rule of `rfx-step6n`: the walk follows it only for tests that can
  build a type inheriting the method; at most 32 runtime types, 64 need groups).
- Tests: public `test*`, `#[Test]`, `@test`; `setUp` and `#[Before]` run for each test
  of their class. A string callable (`[$this, 'onEvent']`) is a use the walk follows
  (`Spec::string_uses`); `--at` leaves it out. Walk depth 12, 900 functions.
- `line_filter`: a heredoc or nowdoc is a string (`I'm` inside opened a quote before).

Known weakness: precision. Interface dispatch and the spec runners reach most tests:
`isEscapable` 8 wanted / 133 listed, `setActive` 2 / 127, `finished` 4 / 113 (tune).
C#'s live round failed D5 on the same shape.

### Live round 1: Sonnet 5.5, held sessions 1–2 (2 × 8 questions), `rfx-step6o`, 6 trials per arm (2026-11-28, 02:17–02:31 EST)

`results-sessions/sonnet55-php-tests1`. Cost is API-equivalent plan usage (Max plan).

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 52 | 44 | 0 | 40 | 0 | 1.045 | 0.898 |
| L | 12 | 52 | 44 | 0 | 37 | 0 | 0.980 | 0.930 |
| S | 12 | 39 | 31 | 8 | 21 | 0 | 0.882 | 0.876 |

Ratio vs A (median of per-session medians): L cost 0.96×; S cost **0.84×**, weighted
0.80×, turns 0.81×. **D5 not met**: S is cheap enough but 0.022 less accurate. Arm L was
offered the `LSP` tool and never called it (as in the C# rounds).

Cause: 7 of 96 S answers copy a walk list of 104–135 tests (`getStartLine` 3 of 6
trials, 116 listed for 16 wanted, accuracy 0.23; `getInnerSeparator`,
`advanceBySpaceOrTab`, `toArray`, `getMinLength` 1 each). Every other S answer is as
accurate as A's. The lists have one shape: about 100 functional tests call
`MarkdownConverter::convert` / `MarkdownParser::parse`, reach the target 4+ hops down
through guards that read the Markdown input (`if ($blockStart->isReplaceActiveBlockParser())`
before `prepareActiveBlockParserForReplacement`: only setext headings and tables set
it), and only 3–19 of them run it. `convert` is no hub (`HUB_USES` counts callers
outside tests). One miss: `AbstractBlockTest::testGetStartLine` calls it on
`new class extends AbstractBlock {}`, a type the spec does not read.

### The `check` text (`rfx-step6p`, 2026-11-28, 2.3.1 dev; uncommitted)

The user chose a text fix over recording PHP as D5 not met. Past 50 tests
(`WALK_LIKELY_MIN`), the walk's JSON carries `check` and the text a
`check before you list:` line: the walk checked only settings (`unset`), not what a
test feeds in; when a guard reads the input (the text a parser gets, a file, an
argument), list only the tests whose input makes it true; do not copy the list
unchecked. `SKILL.md` (the tests row) and `hooks/routing.md` say the same
(`routing.md` cap 1450 → 1500 bytes). Same build: `new class extends Foo {}` is a Foo
when it declares no method (`new_type`).

Why not a smaller rule. Tune probes with ≤ 60 key tests whose walk kept over 100 had
precision 0.02–0.18 in every corpus; probes with more key tests, 0.36–0.85 (lists of
100+ are often right). Moving the tests that reach the target only through a function
many tests call (`convert`) out of the list gave commonmark tune copy F1 0.586 → 0.565
and recall 1.000 → 0.683, and no gain elsewhere. So the list stays whole and the agent
is told to check it.

Offline: Rust byte gate 162 of 938 differ, every one only by `check` (81 JSON, 81 text:
exactly the walks past 50 tests); PHP tune and the other corpora equal to `rfx-step6o`;
1,611 tests pass.

Live, Sonnet 5.5, 6 trials per arm, new held questions (2026-11-28, 15:47–16:42 EST);
cost is API-equivalent plan usage, ratio = median of per-session medians:

| round | A acc | L acc | S acc | S cost vs A | copied lists (S) |
| --- | --- | --- | --- | --- | --- |
| PHP round 2, commonmark sessions 3–4 | 0.926 | 0.915 | **0.976** | 1.08× | 0 (round 1: 7) |
| C# round 3, yamldotnet sessions 5–6 (14 questions) | 0.948 | 0.967 | 0.971 | 1.01× | 1 (round 2: 10) |
| Rust check, ripgrep + tokio `session-tests` (A, S) | 0.931 | — | **0.983** | 0.87× | 0 |

- **D5 not met** on PHP (+0.050 accuracy at 1.08×) or C# (+0.023 at 1.01×); met on the
  Rust check (+0.052 at 0.87×, no loss from the text).
- The text removed the copies and moved S above A in every round. The cost moved to
  the large walks: PHP round 2, 8 questions past 50 tests: S 0.968 vs A 0.900 at 1.18×
  A's cost; the other 8: S 0.984 vs 0.951 at 0.90×. Round 1 (old text), past 50: S
  0.784 vs 0.866 at 0.77×.
- Arm L made 0 LSP calls in every PHP and C# round.
- PHP round 3 (2026-11-30, walk trim): S 0.978 vs A 0.938 at 0.95×; pooled 1–3 0.95× at
  +0.022. See step 6f, "Walk trim: Ruby round 3, PHP round 3, Rust check".

## Step 6e: Ruby L2 and L3 (started 2026-11-28, 2.3.1 dev)

### Corpus and keys (`ml_keys.py`, `ml/rbkeys.rb`, `ml/rb/rfx_probe.rb`, 2026-11-28)

- **liquid** (`Shopify/liquid` `v5.14.0`, `4e39ae4cc3da73921923c0669e0fc84a66b2f696`):
  7.1k lines of code (`lib/`), 12.4k of tests (`test/integration`, `test/unit`);
  minitest 5.25.4, 1,062 tests in 0.5 s on Ruby 3.4.12 (`nix build nixpkgs#ruby_3_4`;
  `lru_redux` and `stackprof` in `GEM_HOME=/scratch/cache/ruby-gems`). Tests reach the
  tags, filters and drops through `Template.parse(…).render` and `assert_template_result`,
  as commonmark's reach its parsers. Tried and dropped: rdoc (a 16.9k-line generated
  parser in `lib/`, a V8 gem), rack (`describe`/`it` blocks: 877 of 938 tests), rexml,
  net-imap, irb (measured, not keyed).
- **L1 fix found here:** a whole-identifier search wrapped the pattern in `\b…\b`, and
  no word boundary follows `?` or `!`: `rfx locations 'blank?'` found 0 of 32 lines.
  `filter::whole_word_regex` puts `\b` only at an edge that is a word character
  (`::new` still matches `Foo::new`). Plain `refs` site F1 on liquid: tune 0.570 →
  0.663, held 0.667 → 0.714.
- **Definitions** (`ml/rbkeys.rb`, Prism 1.5.3): 531 `def`s in `lib/` (`def self.x` and
  `class << self` are singletons); `overrides`: a superclass or included module in
  `lib/` declares the name too (84).
- **Candidates:** 5–30 whole-word uses (`rg -w -F` for `?`/`!` names) in 2+ files, a
  name defined up to 6 times. Left out: overrides, setters and operators, hooks that run
  without their name (`initialize`, `method_missing`, `to_s`, `each`, `call`, …). 138.
- **Keys from one traced run** (`ml/rb/rfx_probe.rb`, loaded with `ruby -r`, 9 s): a
  `TracePoint(:call)` on every candidate's `def` line; the running test comes from a
  `Minitest::Test#run` prepend (setup and teardown count), at the `def` line of the
  class or module that declares it. The one test that counts object allocations
  (`test_interrupt_avoids_object_allocations`) fails under the trace and is left out.
  - Tests (`tasks/ml_tests_keys_liquid.json`): 129 of 138 probes reach a test (median
    11, max 965), 86 with ≤ 60 (41 tune, 45 held). All 1,023 key tests are `def test_`
    lines in test files. The 9 "no test" probes run at load time or not at all
    (`register_tag`, `default_resource_limits`).
  - Callers (`tasks/ml_callers_keys_liquid.json`): the call site is the caller's frame
    (a C frame such as `Array#each` or `public_send` repeats the caller's line, so the
    caller is the first frame whose next one is on another line). 104 keys with 1–25
    sites (52 tune, 52 held). A runtime key is a lower bound, as Python's. 113 sites in
    52 keys do not name the method (`public_send` in `StrainerTemplate#invoke`, which
    runs a filter named in a template): `dynamic_sites`, out of the key. So the filters
    (`rstrip`, `modulo`) have no callers key, only a tests key.
- **Grading** (`session_bench.grade_py_tests` with `RB_DEF`): a line inside a test
  counts as its `def` (by indentation; a test's `end` line too). 8,632 of 8,656 body
  lines of the key tests map to their test; the 24 others are inside multi-line strings
  that start at column 0.
- **Arm L:** ruby-lsp 0.26.3 (`plugins/lsp-ruby`; Claude Code's official ruby-lsp
  server). It stops when a `Gemfile` has no `Gemfile.lock`; the wrapper sets
  `BUNDLE_GEMFILE` to an empty one. A references query answers in 0.1 s.

### Gates, stated before the Ruby spec exists (2026-11-28)

- Baseline (with the `?` fix): plain `refs` site F1 **0.663** tune, **0.714** held;
  `--at` errors on all 104.
- **L2 (held, scored once, blind):** `--at` site recall ≥ **0.95** against the runtime
  key; site F1 above plain refs; a hand check of up to 20 `This` lines outside the key
  (seeded sample): ≥ 90 % are uses of that definition. (Python's gates: a runtime key
  punishes a correct `This` that no test runs.)
- **L3 (held, blind first score reported):** walk recall (≤ 60 tests) ≥ **0.90**
  (Python's gate). Ruby writes no types, and liquid runs its filters by name from the
  template text (`{{ x | rstrip }}` → `public_send`), which no static walk sees without
  a string rule.
- **Live (deciding):** a Sonnet 5.5 round S vs A and L (ruby-lsp) meets D5.

### Results: the Ruby spec (`src/bind/ruby.rs`, 2026-11-29, 2.3.1 dev; uncommitted)

| Score | Tune, final | Held, blind (once) | Held, after fixes (not blind) |
| --- | --- | --- | --- |
| `--at` site F1 (plain refs) | **0.964** (0.669) | 0.901 (0.714) | 0.953 (0.735) |
| `--at` site F1 with `possible` | 0.877 | 0.853 | 0.911 |
| `--at` recall | 0.976 | **0.907** | 0.962 |
| callers | 0.928 | 0.814 | 0.918 |
| possible lines | 66 | 37 | 37 |
| walk recall, ≤ 60 tests | 0.954 (41 probes) | **0.916** (45 probes) | — |
| walk F1, ≤ 60 tests | 0.871 | 0.678 | — |
| walk likely-first F1, ≤ 60 | 0.872 | 0.662 | — |
| walk recall, all probes | 0.908 (64) | 0.909 (65) | — |
| slowest walk | 4.4 s | 3.1 s | — |

- **L2 recall gate failed** (0.907 blind against 0.95). Site F1 is above plain refs and
  the hand check passed: 5 of 5 held `This` lines outside the key are real uses
  (`limits.method(:increment_write_score)`, `self.class.raise_syntax_error`, …). The held
  misses were a parameter typed only by its call sites (`p.argument`), and `Possible`
  lines (`include_node.for_loop?`: Render defines it too; `forloop&.send(:increment!)`).
- **L3 gate met** on held (0.916 ≥ 0.90). Held misses: `translate` (recall 0.09),
  `Lexer#raise_syntax_error` (0.15), `RangeLookup` `to_integer` (0). Held precision is
  low on hubs whose tests a guard or the template text selects (`markup_context` 47 of
  810, `with_disabled_tags` 44 of 679, `add_filters` 23 of 680): the `check` text case.
- **Scorer change** (`score_ml_at.py`): a key's `dynamic_sites` (a `send(m)`, a bare
  `super`) are don't-care, like dispatch sites. fzf, hono, click, gin, jsoup, kotlinpoet
  and yamldotnet scores do not change.
- **`line_filter`:** Ruby heredocs (`<<~X`, `<<-X`, `<<X`, quoted names) and `%` literals
  (`%q() %w[] %i{} %r||` …, interpolation kept as code) are strings. Before, template
  text in `%(…)` reached `--at` once strings were uses. Plain refs tune 0.663 → 0.669.

Walk recall on tune (≤ 60 tests): 0.473 (first walk) → 0.683 → 0.886 (F1 0.799) with
string uses in test files (`{{ x | rstrip }}` runs `rstrip`), `setup` hooks, class-body
setup and reflective sends (`X.instance_methods(false)` + `send`); → 0.954 (F1 0.871)
with dispatch.

The dispatch rule (`BoundLine.dispatch` on a `This` line, a walk edge's need):
- A call that is the target's only through the subclass rule (`strict2_parse(markup)` in
  `ParserSwitching`, which `Tag` includes, runs `Cycle#strict2_parse` only on a Cycle)
  needs a runtime class: a class whose lookup of the name finds the target (at most 32).
- `X.new` is a use of `X#initialize` (`implicit_words`), and a bare `new` in
  `Tag.parse` a hop to each subclass's `initialize`.
- An untyped call is a dispatch only when no core class has the name. With core names
  too (`key?`, `split`, `fetch`), 9 tune probes went from exact to 47–858 tests.
- The need is met by the class name as a constant or identifier in code (not in a
  comment: `BlockBody#render_to_output_buffer` says "Block or Include tags"), or by a
  registry key (`'cycle' => Cycle`, `register_tag("render", Render)`) in a string or
  symbol on the test side (`test/`, `spec/`, minitest files). A library string names
  keys by accident (`"errors.argument.include"`). `setup` counts for each test of its
  class (`Spec::setup_groups`).
- `Tag#safe_parse_expression`: recall 0 → 1.00, 773 → 168 tests for 28 wanted. The rest
  are tag tests that do not parse in `strict2` mode: a guard, not a dispatch.

Other specs: `walk.rs` reads `dispatch` on a `This` line, and every other spec sets it
only on `Possible` lines, so their output cannot change. Before the live round: 1,622
tests pass; `cargo fmt` clean (the generated `ruby_core.rs` tables are
`#[rustfmt::skip]`); no clippy warning in the changed files. Binary `rfx-step6e1`.

### Live round 1: Sonnet 5.5, held sessions 1–2 (2 × 8 questions), `rfx-step6e1`, 6 trials per arm (2026-11-29, 03:13–03:18 EST)

`results-sessions/sonnet55-rb-tests1`. Cost is API-equivalent plan usage (Max plan).

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 44 | 36 | 0 | 24 | 0 | 0.800 | 0.909 |
| L | 12 | 36 | 28 | 0 | 21 | 0 | 0.591 | 0.896 |
| S | 12 | 42 | 34 | 8 | 16 | 0 | 0.788 | 0.972 |

Ratio vs A (median of per-session medians): L cost 0.79×; S cost **1.02×**, weighted
0.99×, turns 1.02×. **D5 not met**: +0.063 accuracy at 1.02× (the gate is ≤ 1.0×).
Arm L made 0 LSP calls and cost 0.79× A: the noise between two equal arms here.

Per question: S wins the small filter questions (`rstrip`, `truncatewords` 0.67 → 1.00:
A misses the test that names the filter in a template). Half of every arm's cost is two
questions: `translate` (46 tests; the walk found 0.09 of them on held: S 0.76 at $0.425
vs A 0.67 at $0.337, one trial made 8 `rfx` calls) and `markup_context` (47 tests; the
walk listed 810: S 0.93 at $0.410 vs A 0.99 at $0.394). Both are held probes: not tuned.

### Live round 2: held sessions 3–4 (16 new questions), `rfx-step6e1`, 6 trials per arm (2026-11-29, 03:19–03:23 EST)

`results-sessions/sonnet55-rb-tests2`.

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 34 | 26 | 0 | 20 | 0 | 0.486 | 0.896 |
| L | 12 | 36 | 28 | 0 | 22 | 0 | 0.514 | 0.884 |
| S | 12 | 32 | 24 | 6 | 16 | 0 | 0.512 | 0.929 |

S cost 1.05× A, weighted 1.03×; L 1.10×. **D5 not met** (+0.033 at 1.05×).

Session 3: S made 1–2 `rfx` calls per trial (7–15 in the other sessions). Its first
question, `Block#unknown_tag`, got a 354-test walk for 4 wanted tests with the `check`
line (a guard reads the template: only a tag that a block does not know runs it); the
agent read the templates by hand ($0.21 of the session's $0.61) and used grep for the
next 7 questions. PHP round 1's shape: a large walk through input guards. Held probe:
not tuned.

**Pooled, 4 sessions × 6 trials:** S 0.950 vs A 0.902 (+0.048), L 0.890; S cost 1.03×
A (per session 1.02, 1.02, 1.05, 1.05), L 0.96×. **Ruby: L2 and L3 landed; D5 not met
(accuracy up, cost at parity)**, as PHP and C#. Arm L made 0 LSP calls in both rounds.

Round 3 (2026-11-30, walk trim): S 0.964 vs A 0.845 at 1.21×; pooled 1–3 1.03× at
+0.072. See step 6f, "Walk trim: Ruby round 3, PHP round 3, Rust check".

## Step 6f: C L2 and L3 (started 2026-11-29, 2.3.1 dev)

### Corpus and keys (`ml_keys.py`, `ml/ckeys.py`, `ml/c/rfx_probe.c`, 2026-11-29)

- **nghttp2** `v1.71.0` (`80dcb8140af050fac91a7e6af4fc6dd013404bd1`): 34.9k lines of
  library code (`lib/`), 202 munit tests in `tests/` (two binaries, `main` and
  `failmalloc`; munit is a submodule, not in the corpus). `src/` (the C++ apps),
  `examples/` and `bindings/` are don't-care. GCC 16.2, clang 21.1.8.
- **Callers key** (`ckeys.py`): clang's JSON AST of every file in the build's
  `compile_commands.json`. A use is a `DeclRefExpr` naming a function, resolved by
  linkage: a name the file declares `static` is that file's function, any other name the
  one external definition. The site is the spelling line (a call in a macro body is on
  the `#define` line). Prototypes are don't-care (`decl_sites`). 225 keys, 1,591 sites;
  3 keys have a site in a `#define` (4 sites, all test helper macros). Check: 5 of 5 by
  hand.
- **Tests key** (`rfx_probe.c`): the tests built with GCC `-finstrument-functions`,
  munit, `main.c` and `failmalloc.c` excluded. The function entered at depth 0 is the
  running test (or munit's `wrap_<test>`, mapped to the test); each test lists every
  function it entered. 225 probes, 212 with tests (166 with ≤ 60). Check: 17 of 17 key
  tests enter the function when run alone, 0 of 5 non-key tests do.
- Baseline (HEAD, `rfx-c0`): plain `refs` site F1 **0.995** tune: no library name is
  defined twice (an `nghttp2_` prefix), so `--at` has little to add over plain refs on
  this corpus. `--at` and the walk error on every key (no C spec).

### Gates, stated before the held scores (2026-11-29)

- **L2 (held, scored once, blind):** `--at` site recall ≥ **0.95** and site F1 ≥ **0.90**
  against the clang key. "Above plain refs" cannot be met here (plain 0.995 on tune);
  record it as not applicable, and not below plain by more than 0.01.
- **L3 (held, blind first score reported):** walk recall (≤ 60 tests) ≥ **0.90**.
- **Live (deciding):** a Sonnet 5.5 round, S vs A and L (clangd), meets D5.

### Results: the C spec (`src/bind/c.rs`, `rfx-step6f1`, 2026-11-29, 2.3.1 dev; uncommitted)

The bind follows C's linkage. A bare `f` in the target's file is `This`. A `static`
target in a `.c` file is that file's own; in a header (`static inline`) it is the target
of every file that defines no `f`. An external target is the target of every file that
neither defines `f` nor declares a `static f`; with several external definitions, a file
that defines none is `possible`. Never: a field (`s.f`, `s->f`, `.f =`), another
definition, a variable or parameter named `f` and its uses in scope, a macro named `f`,
`#ifdef f`. A `#define` body counts as a bare use; a prototype is an `import`. A C++
line is `possible` for a bare `f`. A store (`cb->f = f`, `{ .f = f }`) is `stored`.
L1: `c_test` also takes a `test_…` / `testX…` function in test code and Check's
`START_TEST`, Criterion's `Test`.

The walk got C guards (`go::guard_of` in C's syntax): `if` / `while` / `for`, `?:`,
`&&` / `||`, early exits (`if (rv != 0) return rv;` → `unless rv != 0`), and `switch …
=> case X`, which counts like an `if` (C dispatches on a frame type or a parser state:
`session_mem_recv` calls `session_process_goaway_frame` under `case
NGHTTP2_IB_READ_GOAWAY_DEBUG`). `guard_words` now also drops `x->w` when `x` is bound
(not after `$`, so PHP's `$this->w` is unchanged). Per-file caches (line starts, the
names each file defines) took the slowest walk from 13.6 s to 1.1 s.

| score | tune | held (blind, once) |
| --- | --- | --- |
| plain `refs` site F1 | 0.995 | 0.994 |
| `--at` site F1 | 1.000 | **1.000** |
| `--at` site recall | 1.000 | **1.000** |
| `in` caller | 0.983 | 0.960 |
| walk recall (≤ 60 tests) | 0.998 | **0.982** |
| walk F1 (≤ 60) | 0.570 | 0.611 |
| likely-first F1 (≤ 60) | 0.588 | 0.631 |

**L2 met** (recall 1.000 ≥ 0.95, F1 1.000 ≥ 0.90, not below plain). **L3 met** (0.982 ≥
0.90). The walk's weak point is precision: the receive loop. 55 tests feed bytes to
`nghttp2_session_mem_recv2`, so every frame handler lists them all (`on_goaway_received`:
56 listed for 1). No walk lists more than 137 tests (Ruby's `unknown_tag`: 354).
1,626 tests pass.

Arm L: clangd 21.1.8 (`plugins/lsp-c`; the wrapper writes a compile database for the
trial's tree with the build's defines, the generated headers and munit from
`/scratch/cache/lsp-c/include`). `clangd --check` parses `lib/nghttp2_session.c` and
`tests/nghttp2_session_test.c` with 0 errors.

### Live round 1: Sonnet 5.5, held sessions 1–2 (2 × 8 questions), `rfx-step6f1`, 6 trials per arm (2026-11-29, 10:10–10:19 EST)

`results-sessions/sonnet55-c-tests1`.

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 50 | 42 | 0 | 36 | 0 | 1.021 | 0.934 |
| L | 12 | 50 | 42 | 0 | 34 | 0 | 1.086 | 0.912 |
| S | 12 | 40 | 32 | 8 | 19 | 0 | 0.955 | 0.941 |

S cost 0.96× A (per session 1.06, 0.87), weighted 0.93×, turns 0.85×; L 1.00×.
**D5 not met** (+0.007 at 0.96×). Arm L made 0 LSP calls (as in every earlier round).
S ran the walk once per question and then checked it with `grep` / `sed` (the `check`
text). Its two losses (Q1 `nghttp2_frame_priority_free` 0.80 vs A 0.93, Q3
`nghttp2_frame_window_update_free` 0.88 vs 0.96) are one trial each that copied the
`likely` list: 55 tests named `NGHTTP2_PRIORITY`, the function or `type`. `type` came
from `switch frame->hd.type`, a member of a local. The fix (`rfx-step6f2`):
`guard_words` drops the rest of a member chain that starts with `->` on a bound name
(`frame->hd.type`); a chain with no `->` (Rust's `self.config.binary`) and PHP's
`$this->x` are unchanged. Tune likely-first F1 (≤ 60) 0.588 → 0.618, recall 0.998.
Q1's `likely` is now the 3 key tests. Judged on tune; round 2 uses new held sessions.

### Live round 2: held sessions 3–4 (16 new questions), `rfx-step6f2`, 6 trials per arm (2026-11-29, 10:28–11:03 EST)

`results-sessions/sonnet55-c-tests2`. Held walk with the chain fix (not blind):
likely-first F1 (≤ 60) 0.631 → 0.729, recall 0.982.

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 54 | 46 | 0 | 34 | 0 | 0.982 | 0.926 |
| L | 12 | 50 | 42 | 0 | 32 | 0 | 0.959 | 0.927 |
| S | 12 | 37 | 29 | 9 | 15 | 0 | 0.826 | 0.924 |

S cost 0.82× A (per session 0.94, 0.70), weighted 0.76×, turns 0.73×; L 1.03×. The
cost side of D5 is met, but accuracy is 0.002 below A: **D5 not met** (it needs equal or
better). S's losses are input guards: on `nghttp2_session_add_window_update` all 6 S
trials added the two `consume_stream` tests, which the walk reaches through
`nghttp2_session_consume` but a window-size condition stops at run time (0.90 vs 0.97);
`nghttp2_ratelim_update` is noisy in both arms (S 0.78, A 0.84).

**Pooled, 4 sessions × 6 trials (two binaries; the fix changed only `likely`):** S 0.933
vs A 0.930 (+0.003), L 0.919; S cost 0.90× A (per session 1.06, 0.87, 0.94, 0.70), L
1.03×. **C: L2 and L3 landed; D5 not met (accuracy at parity, cost 0.90×)**. The best
step-6 result so far (PHP, C# and Ruby: cost at parity). Arm L made 0 LSP calls.

### Live round 3: held sessions 5–6 (16 new questions), `rfx-step6i`, 6 trials per arm (2026-11-30, 10:33–10:44 EST)

`results-sessions/sonnet55-c-tests3`; pooled: `results-sessions/sonnet55-c-pooled3`.
C code as `rfx-step6f2` (held walk ≤ 60 unchanged: recall 0.982, likely-first F1 0.729).
Gate stated before the run: D5 on the pooled rounds 1–3, round 3 reported alone too.

| round | A acc | L acc | S acc | S cost vs A | L cost vs A |
| --- | --- | --- | --- | --- | --- |
| 3 (sessions 5–6) | 0.949 | 0.972 | **0.975** | 0.87× | 0.93× |
| pooled 1–3 (36 sessions per arm) | 0.937 | 0.937 | **0.947** | 0.90× | 1.03× |

- **D5 not met** for C: round 3 misses the cost side by 0.02× (+0.026 accuracy);
  pooled 0.90× at +0.010. By mean session cost S is 0.82× A ($0.736 vs $0.901), but the
  gate is the median of per-session medians.
- S's one loss: `nghttp2_stream_detach_item` (13 wanted, walk 128): S 0.66 vs A 0.92.
  One trial copied all 128 tests; the other five added 5–11 `submit_data` tests that
  reach the target only if a callback returns `NGHTTP2_ERR_TEMPORAL_CALLBACK_FAILURE`
  (an input guard).
- S costs more than A on the easy questions (session 5: 1–7 tests each), e.g.
  `nghttp2_frame_origin_free` $0.113 vs $0.065, with `likely` naming exactly the 4
  wanted tests. The walk's text is 7–12 KB there (20 guard lines, 137 grouped tests;
  `--json` 15–17 KB, which S often asks for), and S still checks the list with grep.
  Its wins are the hard ones (`nghttp2_hd_decode_length`: S 1.00 at $0.029, A 0.36 at
  $0.308). Arm L made 0 LSP calls again.
- Correction (2026-11-30): the walk text is not what makes S lose there. S's tool
  output per session is 81 KB (walk 45, file reads 28, grep 12), A's 74 KB (file
  reads 61, grep 27.5). S's first-turn context is 17.5K tokens, A's 20.0K. S wins by
  taking fewer turns, and loses where it takes as many as A.

### Walk trim: names only for the `likely` tests (`rfx-step6j`, 2026-11-30, 2.3.1 dev; uncommitted)

When a walk has a `likely` list, the text (`src/cli/tools.rs` `walk_text`) keeps the
test names of the likely tests only. Every other grouped test shows its line only. The
header says so: `names for the likely tests only, --json has all`. `--json` is
unchanged. Names were 70–75 % of the grouped list, and each walk stays in the
session's context for every later turn.

Mean walk text per call, tune ≤ 60 (`rfx-step6i` → `rfx-step6j`):

| corpus | before | after | change |
| --- | --- | --- | --- |
| nghttp2 (C) | 6.00 KB | 4.37 KB | −27 % |
| YamlDotNet (C#) | 8.37 KB | 7.43 KB | −11 % |
| commonmark (PHP) | 11.15 KB | 9.36 KB | −16 % |
| liquid (Ruby) | 3.58 KB | 2.53 KB | −29 % |
| zigimg | 4.55 KB | 3.54 KB | −22 % |

Rust byte gate (`gate1b.py`, ripgrep + tokio + delta): 938 runs, 40 differ, all of them
text runs with `--tests`; no `--json` run changed. Suite: 1651 passed, 0 failed.

### Live round 4: held sessions 7–8 (16 new questions), `rfx-step6j`, 6 trials per arm (2026-11-30, 17:27–17:49 EST)

`results-sessions/sonnet55-c-tests4`; pooled: `results-sessions/sonnet55-c-pooled4`.
Gate stated before the run: D5 on round 4 alone, pooled rounds 1–4 reported too; S's
walk text per session below round 3's 45 KB.

| round | A acc | L acc | S acc | S cost vs A | L cost vs A |
| --- | --- | --- | --- | --- | --- |
| 4 (sessions 7–8) | 0.935 | 0.944 | **0.958** | **0.76×** | 1.00× |
| pooled 1–4 (48 sessions per arm) | 0.936 | 0.939 | **0.950** | 0.90× | 1.01× |

- **Round 4 alone meets D5** (0.76× at +0.023). **Pooled 1–4 does not** (0.90× at
  +0.014; pooled 1–3 was 0.90× too).
- The trim does not explain round 4's number. S/A cost per session over the 8 sessions:
  1.06, 0.87, 0.94, 0.70, 1.25, 0.50, 0.56, 0.95. Question mix moves a 2-session round
  by more than any text change.
- The trim's own effect: S's 104 round-4 walk calls, replayed on both binaries, are
  607.0 KB with the old text and 466.6 KB with the new (−23 %; 50.6 → 38.9 KB per
  session). Observed walk text per session: 41.0 KB (round 3: 45.1 KB, other
  questions). Estimated from the transcripts (each saved byte re-read on every later
  turn): 2.8–6.4 % of S's weighted tokens per trial, median 4.8 %.
- S did not ask for `--json` more: 8 % of walk calls (rounds 1–2: 1–2 %, round 3: 30 %).
- S is below A on 3 of 16 questions (`nghttp2_hd_huff_decode` 0.93 vs 0.95,
  `nghttp2_time_now_sec` 0.81 vs 0.86, `nghttp2_hd_entry_free` 0.88 vs 0.92), all at
  lower cost (e.g. $0.315 vs $0.755). Arm L made 0 LSP calls again.

### Walk trim: Ruby round 3, PHP round 3, Rust check (`rfx-step6j`, 2026-11-30, 17:55–18:39 EST)

Sonnet 5.5, 6 trials per arm. Results: `results-sessions/sonnet55-rb-tests3`,
`sonnet55-php-tests3`, `sonnet55-rust-check6k`; pooled `sonnet55-rb-pooled3`,
`sonnet55-php-pooled3`. Gates stated before the run: D5 on each round alone, pooled
rounds 1–3 reported too; the Rust check (questions already used, not blind) must keep
S's accuracy and its cost ratio near `sonnet55-rust-check6p` (old text: 0.87× at 0.983).

| round | A acc | L acc | S acc | S cost vs A | per session |
| --- | --- | --- | --- | --- | --- |
| Ruby 3 (liquid sessions 5–6, 13 questions) | 0.845 | 0.893 | **0.964** | 1.21× | 1.42, 1.01 |
| Ruby pooled 1–3 | 0.883 | 0.891 | **0.955** | 1.03× | 1.02, 1.02, 1.05, 1.05, 1.42, 1.01 |
| PHP 3 (commonmark sessions 5–6) | 0.938 | 0.840 | **0.978** | 0.95× | 1.01, 0.89 |
| PHP pooled 1–3 | 0.921 | 0.895 | **0.943** | 0.95× | 0.84, 0.83, 1.06, 1.10, 1.01, 0.89 |
| Rust check (ripgrep + tokio, A and S) | 0.971 | — | **0.986** | 0.88× | 0.92, 0.84 |

- **D5 not met** on Ruby (+0.119 at 1.21×; pooled +0.072 at 1.03×) or PHP (+0.040 at
  0.95×; pooled +0.022 at 0.95×). The Rust check holds (0.88× at +0.015; old text 0.87×
  at +0.052, with A 0.931 then, 0.971 now).
- Ruby session 5 (1.42×), per session: S greps as much as A (71 vs 74 KB) and adds the
  walk (43 KB) and twice A's file reads (58 vs 24 KB). It checks the walk instead of
  trusting it. Three of its 8 walks are weak (held scores, `rfx-step6j`; not tuned):
  `add_filters` 680 tests for 23 wanted (F1 0.07), `remove_blank_strings` 279 for 47
  (recall 0.89, F1 0.26), `to_integer` (RangeLookup) 0 for 6 (recall 0.00). A answers
  those fast and short (0.76–0.85); S reaches 0.97–1.00 at 1.3–2× A's cost.
- The trim does not move a language past D5 by itself: its saving (about 5 %) is
  smaller than each miss. What is left in Ruby and PHP is the walk's precision on hub
  functions (every render goes through them) and its recall gaps.

### `likely` on tune: what static words can and cannot find (2026-12-01, 2.3.1 dev; nothing kept)

Question: can `likely` (marked past 50 tests) shortlist the wanted tests of a big walk
with a small key, the case that makes S check with grep in C, Ruby, PHP and C#?
Tune only (`rfx-step6j`, liquid, commonmark, yamldotnet, nghttp2, zigimg).

Baseline likely-first F1 (plain list F1 first):

| corpus | all probes | ≤ 60 tests |
| --- | --- | --- |
| liquid (Ruby) | 0.804 → 0.640 | 0.871 → 0.872 |
| commonmark (PHP) | 0.658 → 0.543 | 0.586 → 0.589 |
| YamlDotNet (C#) | 0.750 → 0.632 | 0.684 → 0.692 |

- On big keys `likely` marks a few tests and lowers F1; on small keys it adds almost
  nothing. In commonmark it is precise but narrow (`Link::getTitle`: 9 marked, 7
  wanted, 48 in the key): it finds the unit tests that name the type
  (`LinkRendererTest`); the rest reach the target through the Markdown they parse.
- **Ruby guards (tried, reverted).** Ruby is the only bound language without
  `guard_parts_outer`: its walk has no guard lines and its `likely` words are the name
  and the type only. A port of Python's `guard_of` (`if` / `unless` / `elsif` /
  modifiers / ternary / loops / `case … when` / `&&` `||`, early exits), `bound_names`
  and Ruby stop words (patch kept in the session scratchpad, `patch_rb_guards.py`):
  liquid tune likely-first F1 0.640 → 0.629, ≤ 60 0.872 → 0.872; 4 of 64 probes
  changed (`to_liquid_value` lost a right list); walk text 2.53 → 2.73 KB (+8 %). Every
  liquid held question with ≤ 60 tests is used (sessions 1–6), so no blind live check
  is left. Reverted.
- **Nearness (simulated, not built).** Marking tests by the length of their chain to
  the target (≤ 1, 2, 3 hops, alone or with `likely`), on walks past 50 tests with
  ≤ 60 key tests: F1 stays 0.11–0.47 in every corpus (commonmark 0.286 list, 0.293
  `likely`, 0.293 best; nghttp2 0.304, 0.382, 0.414; YamlDotNet 0.115, 0.140, 0.140).
  Test helpers (`assert_template_result`) make every chain long.
- Conclusion: in these corpora the wanted tests of a big walk are chosen by input data
  (Markdown, Liquid templates, YAML documents, HTTP/2 frames). Names, guard words and
  call distance do not separate them. A static `likely` has a low ceiling there; the
  walk list plus the `check` text is the honest answer.

### Kotlin round 4, Python round 3 (`rfx-step6j`, 2026-12-01, 13:48–14:01 EST)

Sonnet 5.5, arms A, L, S, 6 trials. Results: `results-sessions/sonnet55-kotlin-tests4`
(kotlinpoet held sessions 5–6, 16 fresh questions), `sonnet55-py-tests3` (click held
session 3, 8 fresh questions); pooled `sonnet55-kotlin-pooled4` (sessions 1–6),
`sonnet55-py-pooled3` (round 2's sessions 1–2 + session 3). Gates stated before the
run: D5 on each round alone, pooled reported too.

| round | A acc | L acc | S acc | S cost vs A | per session |
| --- | --- | --- | --- | --- | --- |
| Kotlin 4 | 0.997 | 0.982 | 0.976 | 0.88× | 0.86, 0.90 |
| Kotlin pooled 1–6 | 0.987 | 0.976 | 0.979 | 0.88× | 0.96, 1.00, 0.57, 0.64, 0.86, 0.90 |
| Python 3 | 0.906 | 0.899 | **0.922** | 0.89× | 0.89 |
| Python pooled | 0.933 | 0.936 | **0.956** | 0.89× | 0.80, 0.96, 0.89 |

- **D5 not met** on Kotlin (accuracy −0.008 pooled) or Python (+0.023 at 0.89×).
- Kotlin's loss: `addFileComment` (FileSpec.kt:309) S 0.75 vs A 0.97. The walk lists 10
  tests for 15 wanted and misses 6 in `TaggableTest.kt`; S trusted it and did not grep.
  A recall gap in `src/bind/kotlin.rs` (held question: a fix would not be blind; 2 fresh
  Kotlin questions are left). `throws`: the walk is exact (2 of 2); S added tests.
- Python's loss: `__del__` (`_compat.py:74`) S 0.83 vs A 1.00: the garbage collector
  calls it; the walk lists 1 test, the wrong one. Python's win: `pass_meta_key` S 1.00
  vs A 0.61. 1 fresh Python question is left.

## Step 6g: C++ L2 and L3 (started 2026-11-29, 2.3.1 dev)

### L1 fixes first (2026-11-29, uncommitted)

- **`.h` is C++ when its code is.** `Language::from_path` calls every `.h` C; most C++
  projects (Google, LLVM, Qt) name their headers `.h`. `models::header_is_cpp` reads the
  code lines (not comments, not `#ifdef __cplusplus` regions): `namespace`, `template <`,
  `class X : public`, `public:`, `std::`, `#include <vector>` … nghttp2 `lib/` 27/27 C,
  its `src/` 87/93 C++; leveldb 52 C++, 4 C; glibc 483/483 C. The parser, bind
  (`bind::lang_of`, cached by mtime), result labels and `--lang c|cpp`
  (`OpenIndex::file_language`, read only for a `.h` with a match or under a C/C++
  filter) use it. The walk, freshness and tiers stay path-only (C and C++ are both code).
  Not yet: the indexer's per-file language (stats, imports: the same `#include` rules).
- **Export macros.** tree-sitter-cpp reads `class LEVELDB_EXPORT Status { … }` as a
  function `Status` whose body is the class: every method became a free function and
  every use in it was `in Status`. `parsers::cpp::grammar_text` blanks an all-caps word
  between the class key and the name (same bytes, so rows and offsets hold); the symbol
  parser, the bind table and `--ast` parse that text.
- **Symbols:** a function returning a pointer or a reference (`Env* NewMemEnv(…)`,
  `const Slice& Block::Iter::key()`), `a::B::f`, and in-class methods returning one were
  missing (no `definition` line for `NewMemEnv`).
- **gtest names:** a test is `Suite.Name` (`TEST_F(EnvTest, ReadWrite)` →
  `EnvTest.ReadWrite`, the name `--gtest_filter` takes), not `TEST_F`.

### Corpus and keys (`ml_keys.py`, `ml/cppkeys.py`, `ml/cpp/rfx_probe.cc`, 2026-11-29)

- **leveldb** `29465588d3dfdc80fba5e198037582b8fdb5dd60` (1.23-94): 20.1k lines of library
  code (`db`, `table`, `util`, `helpers`, `include`, `port`), 232 gtest `TEST*` macros
  (`leveldb_tests`, `env_posix_test`; googletest is a submodule, not in the corpus). GCC
  16.2, clang 21.1.8. Don't-care: what the build does not compile (upstream comments
  `fault_injection_test`, `env_test` and `issues/` out of `CMakeLists.txt`; the
  benchmarks, the Windows port, `port_example.h`, `histogram.*`: `CPP_UNBUILT`).
- **Callers key** (`cppkeys.py`): clang's JSON AST of every C++ file in the build's
  `compile_commands.json`. A use is a `DeclRefExpr` or a `MemberExpr`
  (`referencedMemberDecl`) naming a function, resolved by mangled name (internal linkage
  in its own file). Prototypes are `decl_sites`; a name a template leaves unresolved is
  don't-care; a call on a base the definition overrides is a dispatch site (none: the
  candidates override nothing). A gtest body is named `Suite.Name`. 185 keys, 1,038 sites.
  Candidates: a method or function alone on its line, written in the text, not an
  operator, constructor, destructor, override or gtest body, name defined ≤ 6 times,
  5–30 `rg -w` lines in 2+ files.
- **Tests key** (`rfx_probe.cc`): the tests built with GCC `-finstrument-functions`
  (googletest and `/nix/` excluded) and a gtest listener that names the running test
  (`TestInfo::file()` / `line()`, the `TEST` macro's line). A function is known by its
  mangled name, an internal one by the debug line (`nm -l`). 1,483 functions reached;
  167 of 185 probes have tests: 167 steps, 62 with ≤ 60 tests, 32 with ≤ 20 (16:22 EST).
- Baseline (`rfx-cpp0`, the L1 fixes): plain `refs` site F1 **0.853** tune (88 keys):
  `DecodeFrom` (`VersionEdit` vs `Footer`) 0.22 / 0.08, `DebugString` 0.08,
  `CompactRange` 0.20, `RecordReadSample` 0.40. `--at` and the walk error (no C++ spec).

### Gates, stated before the C++ spec exists (2026-11-29)

- **L2 (held, scored once, blind):** `--at` site recall ≥ **0.95**, site F1 ≥ **0.90**,
  and above plain `refs`.
- **L3 (held, blind first score reported):** walk recall (≤ 60 tests) ≥ **0.90**.
- **Live (deciding):** a Sonnet 5.5 round, S vs A and L (clangd), meets D5.

### Results: the C++ spec (`src/bind/cpp.rs`, 2026-11-29, 2.3.1 dev; uncommitted)

The bind resolves a C++ name the way the compiler looks it up, without a build:

- **Classes** by qualified name (`ns::K`, a nested type, the innermost enclosing
  namespace first, then a base class's nested types). Receivers are typed through
  locals, parameters, fields, `auto x = …`, `for (x : xs)`, `new`, casts, smart
  pointers (`unique_ptr<K>`, `shared_ptr`, `scoped_refptr` …), sequences
  (`vector<K>`, arrays), `std::pair` (`.first` / `.second`) and maps (a loop gives
  pairs, `m[k]` the value), and file-local aliases (`typedef SkipList<…> Table;` in
  `MemTable` hides the class `leveldb::Table`; `Alias::f()`).
- **Methods**: `x.m()` / `x->m()` on a typed receiver; a bare `m()` is `this->m()`, so
  a virtual one may run an override (`possible`); `K::m()`; arity with default
  arguments; static methods; a gtest fixture method from its `TEST_F` bodies.
- **Free functions** by namespace and linkage (an anonymous namespace or `static` is
  its file's own), `using namespace`, `using ns::f;`, `::ns::f`, and
  argument-dependent lookup (`RepairDB(name, options->rep)` finds `leveldb::RepairDB`
  through `leveldb::Options`).
- **Constructors**: `new K(…)`, `K x(…)`, `K x;`, `K x[n];`, `K(…)`, `K{…}`,
  `std::make_unique<K>(…)`, `: K(…)` in a derived constructor, a base class, a field of
  type `K`, by argument count. `--at` on the class line means every construction.
  A destructor `~K` runs where a `K` is built: the walk searches `K` for it
  (`MutexLock l(&mu)` unlocks in `~MutexLock`).
- **Never**: a pointer or reference declaration, a parameter, a return type, a use in
  `#if 0`, a macro body.

Parser fixes (`parsers::cpp::grammar_text`, same bytes): thread-safety annotations
(`GUARDED_BY(mu_)`, `EXCLUSIVE_LOCKS_REQUIRED(…)` after a declarator) and a
preprocessor conditional inside a list (`Limiter(int m) : #if !defined(NDEBUG)
max_(m), #endif allowed_(m)`) become spaces. The second made one ERROR node of
`util/env_posix.cc` lines 39–929, so every definition after it was lost. The "most
vexing parse" `Random rnd(test::RandomSeed());` is a call. L1: `void Harness::Test(…)`
is a method, not a gtest (a test macro has no return type). The walk: depth 12,
`hub_by_callers`, 900 functions (as C#); the default depth 8 stopped short of
`BlockBuilder::Reset`'s tests.

| score | tune (`rfx-cpp9`) | held, blind (`rfx-cpp5`, once, 18:32 EST) | held after fixes (`rfx-cpp9`, not blind) |
| --- | --- | --- | --- |
| plain `refs` site F1 | 0.853 | 0.782 | 0.782 |
| `--at` site F1 | 0.996 | **0.951** | 0.989 |
| `--at` site recall | 1.000 | **0.947** | 0.989 |
| `in` caller | 0.994 | 0.950 | 0.989 |
| walk recall (≤ 60 tests) | 1.000 | **0.952** | 0.961 |
| walk F1 (≤ 60) | 0.559 | 0.502 | 0.506 |
| likely-first F1 (≤ 60) | 0.434 | 0.371 | 0.377 |
| walk recall (all probes) | 1.000 | 0.958 | 0.984 |

**Blind first score: L2 missed by 0.003** (recall 0.947 < 0.95; F1 0.951 ≥ 0.90 and
above plain 0.782). **L3 met** (0.952 ≥ 0.90). The held misses were general faults,
fixed after the blind score: the `#if` in an initializer list (3 errors and 3 keys at
0), the vexing parse (`RandomSeed`, `BytewiseComparator`), destructor qualifiers
(`DBImpl::~DBImpl`), `std::pair`, class-scoped aliases. Left: `BackgroundThreadMain`
(reached through a function pointer `std::thread` stores), `Mutex::Unlock` past
`~MutexLock` (57 uses: a hub, by design), and precision: the key is the tests that ran
the function, the walk the tests that can reach it (`SSTTableFileName`: 2 run, 96
reach it through `Open`; most low-F1 probes are error paths under `if (!s.ok())`).

Arm L: clangd 21.1.8 (`plugins/lsp-c` now maps `.cc` / `.cpp` too; for leveldb the
wrapper writes a C++17 compile database with the build's defines, and reads
`port/port_config.h` and the googletest headers from
`/scratch/cache/lsp-c/include-leveldb`). `clangd --check` parses `db/db_test.cc`,
`table/table_test.cc`, `table/table.cc`, `include/leveldb/db.h` and `db/db_impl.h` with
0 errors. Sessions: the held probes with ≤ 60 tests (28): `leveldb-session-tests`,
`-2`, `-3` (8 each) and `-4` (4). Grading (`grade_cpp_tests`): a line in a test's body
counts as its macro line; files the build does not compile count neither way.

### Live round 1: Sonnet 5.5, held sessions 1–2 (2 × 8 questions), `rfx-step6g1` (`rfx-cpp9`), 6 trials per arm (2026-11-29, 19:04–19:13 EST)

`results-sessions/sonnet55-cpp-tests1`.

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 42 | 34 | 0 | 27 | 0 | 0.913 | 0.879 |
| L | 12 | 44 | 36 | 0 | 28 | 0 | 0.914 | 0.867 |
| S | 12 | 38 | 30 | 8 | 16 | 0 | 1.023 | 0.870 |

S cost 0.96× A (per session 1.16, 0.77), weighted 0.92×, turns 0.89×; L 0.98×.
**D5 not met** (−0.009 at 0.96×). Arm L made 0 LSP calls. The accuracy gaps are single
trials: S trial 1 scored 0.25 on `AppendEscapedStringTo` (it traced by hand, called the
walk wrong about `DebugString`, which it is not, and dropped the compaction-logging
tests: 3 of 21) and 0.00 on `Abandon`; A trial 5 scored 0.09 on `Abandon`. The cost gap
is the walk's size: on `EncodeKey` (key 16 tests) it lists 101 tests (14 KB); S then
reads the guards by hand ($0.17 vs A $0.10, same accuracy). leveldb's iterators are
one virtual hierarchy: a `Get` reaches `Table::InternalGet`'s `iiter->Seek(k)` on an
`Iterator*`, which may run `MemTableIterator::Seek`. A C# style `dispatch_needs` would
not cut it: `DB::Open` creates a `MemTableIterator` (log recovery), so every DB test
names a creator. `BackgroundThreadMain` scores about 0.03 in every arm: its key has 1
test, because the thread function is entered once per process (a key artifact).

### Live round 2: held sessions 3–4 (12 new questions), `rfx-step6g1`, 6 trials per arm (2026-11-29, 19:17–19:24 EST)

`results-sessions/sonnet55-cpp-tests2`. Same binary as round 1 (no fix between rounds:
none was general and had a clear expected gain).

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 40 | 34 | 0 | 22 | 0 | 0.829 | 0.936 |
| L | 12 | 34 | 28 | 0 | 20 | 0 | 0.681 | 0.901 |
| S | 12 | 32 | 26 | 4 | 16 | 0 | 0.745 | 0.893 |

S cost 0.96× A (per session 0.88, 1.03), weighted 0.90×, turns 0.83×; L 0.88×.
**D5 not met** (−0.043). S lost on `Clear` (0.81 vs 0.91, every trial),
`IsBaseLevelForKey` (0.76 vs 0.90) and `FinishCompactionOutputFile` (0.81 vs 0.88).
On all three the walk lists 96 tests (nearly every test that opens a DB) against keys
of 7–23: the tests that wrote enough data to start a compaction. That is an input
condition the static walk cannot decide; both arms guess from the test bodies, with
answers of the key's size. On `IsBaseLevelForKey`, `TotalCharge` and
`RecordReadSample` S made no Reflex call (median 4 per session, round 1: 8).

**Pooled, 4 sessions × 6 trials:** S 0.881 vs A 0.907 (−0.026), L 0.884; S cost
0.96× A (per session 1.16, 0.77, 0.88, 1.03). **C++: L2 and L3 landed offline (L2's
blind recall missed by 0.003); D5 not met, and accuracy is below A** (the first
step-6 language below A). leveldb is the hard case for a static walk: one virtual
iterator hierarchy joins every read path, and most keys turn on how much data a test
writes. Arm L made 0 LSP calls. `--at` (L2) stays, as for every step-6 language.

## Step 6h: Zig L2 and L3 (started 2026-11-29, 2.3.1 dev)

L1 is in place: `in`, `in_test` and `--tests` name a `test "x" { … }` block by its string.

### Corpus and keys (`ml_keys.py`, `ml/zigkeys.py`, `ml/zig/`, 2026-11-29)

- **zigimg** `319e40dffb06d2873f68072dd8a8170f34654f7f` (zigimg_zig_0.17.0-32): Zig 0.17,
  38.7k lines, 82 `.zig` files, 1,005 functions in `src/`, 526 `test` blocks in `src/`
  and `tests/` (523 pass, 3 skip in 9 s; fixtures from `zigimg/test-suite` @ 997649b,
  beside the key work copy, not in the corpus). Zig 0.17.1 (nixpkgs), LLVM backend.
  Don't-care: `build.zig` (not in the test binary).
- **Definitions** (`ml/zig/zigdefs.zig`): the compiler's own parser (`std.zig.Ast`), every
  function with a body. Its container (`recv`) is the variable a struct is the value of,
  the function a struct is returned by (`fn Foo(comptime T: type) type`), or the file's
  stem for a file with top-level fields (`Image` in `src/Image.zig`).
- **Callers key** (`ml/zigkeys.py`, pyelftools 0.33): the Debug test binary's DWARF.
  After semantic analysis a call names one function, so the compiler is the type checker.
  A use is a direct `call` / `jmp` to a function's first address, an instruction operand
  that is one (the function as a value), at the line-table line of the instruction, or a
  `DW_TAG_inlined_subroutine` at its `call_line` (`inline fn` is always inlined). The
  callee is the subprogram's `decl_file` / `decl_line` (always the definition's `fn`
  line: 0 of 1,038 differ). A use line that does not name the function moves to the
  nearest line within 4 that does, else it is don't-care (`dispatch_sites`: a call through
  an alias, `const toU8 = scaleValue(u8)`). A line that names it in code but has no code
  in the binary is don't-care (`decl_sites`): a `comptime` value (`.to_linear =
  AdobeRGB_TransferFunctions.toLinear`) or a function nothing references
  (`makeAnimatedTestImage`: Zig compiles only what is referenced). Checked against `rg`
  on names defined once: 3,962 key lines; of 1,981 lines with code that name the
  function but are not in the key, 650 are `conversionId(…) =>` switch prongs (a
  compile-time call; 650+ lines, never a candidate) and the rest are fields, locals,
  std methods (`writer.writeByte`) and strings: true non-uses.
- **Tests key** (`ml/zig/rfx_runner.zig`): a probed copy gets
  `if (!@inComptime()) @import("root").rfx_hit(@src());` right after the `{` of every
  function and test body (after a leading `@branchHint`; no line moves), and builds with
  this runner (`.test_runner` in `build.zig`). Each probe site is its own `rfx_hit`
  instantiation with its own `last` (the struct must capture `src`: a type that captures
  nothing is one type for every instantiation). One run, 9 s, 14,315 marks.
- **Candidates:** a function in `src/`, name defined ≤ 6 times, ≥ 4 characters, 5–30
  `rg -w` lines in 2+ files of `src`, `tests`, `zigimg.zig`; not `fn … type` and with code
  in the binary. 170 candidates. Tests keys: 166 with tests (4 run in no test), 160 with
  ≤ 60 tests, 138 with ≤ 20, median 8. Callers keys: 160 with 1–25 sites (545 sites,
  277 no-code lines, 117 alias lines).
- **Baseline** (`/scratch/cache/target/release/rfx`, 42fe012): plain `refs` site F1
  **0.610** tune (67 keys). `--at` and the walk error (no Zig spec).

### Gates, stated before the Zig spec exists (2026-11-29, 21:42 EST)

- **L2 (held, scored once, blind):** `--at` site recall ≥ **0.95**, site F1 ≥ **0.90**,
  and above plain `refs`.
- **L3 (held, blind first score reported):** walk recall (≤ 60 tests) ≥ **0.90**.
- **Live (deciding):** a Sonnet 5.5 round, S vs A and L (ZLS 0.17.0), meets D5.

### L2 results (2.3.1 dev, 2026-11-29)

`src/bind/zig.rs`: a resolver of Zig's names and types on tree-sitter-zig. A bare name
by Zig's scopes (locals, parameters, captures, then the containers around it); `Q.f` by
what `Q` is: a type (`Self`, `@This()`, an `@import`ed file, `build.zig`'s module names,
`Gen(u8)` through the `return struct {…}` of a `fn … type`, `from: FromMethods(@This())`)
or a value (a parameter's type, a local's initializer, a field's type, `for` / `if` /
`while` captures, a tagged union's `switch` prong, `xs[i]`). `std` and other outside
code hold no project function; `std.ArrayList(T).items` is a `T`; a `std` call with a
project type argument returns that type (`reader.takeStruct(png.HeaderData, .big)`). A
`switch` / `if` value, and a function with several `return`s, is a set of
alternatives (`possible` when only some are the target). A decl literal `.init(…)` takes
its result type. An untyped receiver (`anytype`, `comptime T: type`): the target's when
no other function, field or declaration of the project has the name, else `possible`.
tree-sitter-zig reads `!x.f()` as the type `!x`: in an expression it is read as `x`.

| score | tune, final | held, blind (once, 22:15 EST) | held after fixes (not blind, 22:54 EST) |
| --- | --- | --- | --- |
| plain `refs` site F1 | 0.610 | 0.630 | 0.630 |
| `--at` site F1 | **0.985** | **0.952** | 0.961 |
| `--at` site F1 with `possible` | 0.983 | 0.997 | 0.999 |
| `--at` site recall | 0.985 | **0.948** | 0.959 |
| `in` caller | 0.924 | 0.906 | 0.910 |
| possible lines | 10 | 20 | 15 |

**Blind first score: L2 recall missed by 0.002** (0.948 < 0.95; F1 0.952 ≥ 0.90 and above
plain 0.630). Every held miss is a `possible` line (with `possible`, F1 0.997). The
`in` caller misses are callers whose code the binary does not have (no test reaches
them: `makeAnimatedTestImage`), so the key cannot name them. Fixed after the blind
score (general rules, found on held misses): a comptime generic's parameter is
substituted from its call (`FromMethods(@This())` → the struct), `std.meta.activeTag(u)`
and `Tag(U)` give the union's tag type, a `fn` that returns a function gives the set of
the functions it returns (`scaleValue(u8)` → `possible`). Left: `processor` ×2 (a
`comptime` processor: `possible`, honest) and `scaleValue` at color.zig:30 (`possible`).

### L3 results (2.3.1 dev, 2026-11-29)

The walk (`Spec::walks`): guards from `if` / `if` values / `while` / `for` / `switch`
prongs (`switch S => pats`, `else`), `and` / `or`, `x orelse …` (`if X == null`),
`x catch …` (`if X fails`), and early exits in the block before the call
(`if (C) return` → `unless C`; `x orelse return` → `unless x == null`). Bound names:
parameters, locals and `|x|` captures. Depth 16 (`WALK_DEPTH`: zigimg's PNG tests
reach `SlidingWindow.lookahead` through 13 callers; 8 and 12 stopped short).

Function values. A function that goes into a field is `stored`: the walk does not go
up from the function that stores it. Three exceptions, found on the tune half:
1. A store into an initializer of an outside type (`std.Io.Writer.VTable{ .drain =
   drain }`) is not `stored`: `std` runs it for whoever builds the value, so the walk
   goes up from the builder (`Deflate.init`).
2. A store in a container's `const` (`const vtable: std.Io.Writer.VTable = .{ .drain =
   drain }`, `const sRGB = RgbColorspace{ .to_gamma = … }`) has that `const` as its `in`.
   `--at` binds a container `const` too, so the walk goes on through `&vtable` / `sRGB`.
3. A store into a field of a project type (`FormatInterface{ .writeImage = writeImage }`)
   makes each call of that field on a value of the type (`format_interface.writeImage(…)`
   in `Image.internalWrite`) a `possible` line with `dispatch`: the walk follows it.

| walk score | tune, first | tune, final | held, blind (once, 22:54 EST) |
| --- | --- | --- | --- |
| recall, ≤ 60 tests | 0.733 (67 probes) | 1.000 | **0.990** (93 probes) |
| F1, ≤ 60 | 0.624 | 0.572 | 0.614 |
| likely-first F1, ≤ 60 | 0.629 | 0.573 | 0.652 |
| recall, all probes | 0.729 (69) | 0.999 | 0.990 (97) |
| slowest probe | 0.5 s | 1.8 s | 1.8 s |

**Blind first score: L3 met** (0.990 ≥ 0.90). Precision is the walk's breadth: the key
is the tests that ran the function, the walk the tests that can reach it.
`Image.internalRead` picks the format from the file's bytes (`format_interface.readImage`),
so every image-loading test can reach every format's reader (`ccitt` `decode`: 4 run,
91 reach it). `PixelFormatConverter.convert` is a 75-way switch on two formats, so every
conversion test can reach every converter (`addColor`: 10 run, 146 reach it).

Arm L: ZLS 0.17.0 (`plugins/lsp-zig`; the wrapper puts Zig 0.17 first on `PATH`).
Measured with a minimal LSP client (2026-11-29, 20 s after open): `references` on
`isIndexed` (pixel_format.zig:70) returns its 2 lines in the same file, of 10 key sites;
from `tests/`, go-to-definition does not resolve `@import("zigimg")` (`Image.create`: 0
results). `build.zig` loads with no error (`zls.log`).

### Live round 1: Sonnet 5.5, held sessions 1–2 (2 × 8 questions), `rfx-step6h1`, 6 trials per arm (2026-11-29, 22:55–22:59 EST)

`results-sessions/sonnet55-zig-tests1`. Sessions: the held probes with ≤ 60 tests, in
order (`zigimg-session-tests`, `-2`, `-3`, `-4`, 8 each). Grading as C++
(`grade_cpp_tests` with `ZIG_TEST`: a test is its `test` line).

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 46 | 38 | 0 | 32 | 0 | 0.647 | 0.942 |
| L | 12 | 40 | 32 | 0 | 32 | 0 | 0.613 | 0.887 |
| S | 12 | 30 | 22 | 8 | 11 | 0 | 0.469 | 0.892 |

S cost **0.66×** A (weighted 0.61×, turns 0.63×); L 0.90×. **D5 not met**: accuracy
−0.050. S tied or beat A on 14 of 16 questions. It lost on two `Matrix` methods,
`identity` (S 0.21, A 0.56) and `inverse` (S 0.12, A 0.56): the walk listed 52 and 49
tests through `pub const sRGB = RgbColorspace.init(…)`, where the keys have 6 and 3.
A container-level `const` is evaluated at compile time, so `init → inverse` runs in no
test (both keys agree: the runtime marks, and `decl_sites` in the callers key). The
fault was mine: rule 2 above gave the `const` as the caller of every use, calls too.
Arm L made 0 LSP calls (ZLS does not resolve the tests' `@import("zigimg")`).

Fix after round 1 (general: Zig's compile-time evaluation of container declarations):
the container `const` is the caller of a function **value** only (`.to_gamma = …`,
`.drain = drain`); a call in its initializer has no caller, so the walk stops there.
A second general fix, found on the same probe: `fn_ret` of a `fn … type` now keeps a
returned generic (`fn Compressor(c) type { return Deflate(c); }`), so
`Compressor(c).init(…)` binds to `Deflate.init` instead of a `possible` line. With no
sure caller left, the walk took `RgbColorspace.init`'s `possible` lines (the three
`Compressor(c).init`) and reached the PNG tests. After both fixes (`rfx-step6h2`, not
blind for the held half): tune walk recall (≤ 60) 1.000, F1 0.572; held recall 0.990,
F1 0.637 (was 0.613), likely-first F1 0.662, slowest probe 0.5 s (was 1.8 s); `--at`
held F1 0.961, recall 0.959. The `in` caller score moves 0.913 → 0.909: `compress`
(deflate.zig:56) now types `c` and is named as the caller of `Deflate.compress` and
`finish`, but no test references it, so the key cannot name it.

### Live round 2: held sessions 3–4 (16 new questions), `rfx-step6h2`, 6 trials per arm (2026-11-29, 23:14–23:18 EST)

`results-sessions/sonnet55-zig-tests2`.

| arm | sessions | turns | calls | reflex | grep | lsp | cost $ | acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 12 | 45 | 37 | 0 | 30 | 0 | 0.646 | 0.955 |
| L | 12 | 43 | 35 | 0 | 30 | 0 | 0.653 | 0.959 |
| S | 12 | 28 | 20 | 8 | 7 | 0 | 0.380 | **0.992** |

S cost **0.58×** A (weighted 0.53×, turns 0.64×) at **+0.037**; L 1.01× at +0.004.
**D5 met.** S tied or beat A on 15 of 16 questions; it lost only `writePixels` (11
tests: 0.92 vs 0.96). A scored lowest on `rawBytes` (0.78) and the first `toLCHuv` (0.83;
3 functions of that name in `color.zig`). Arm L again made 0 LSP calls.

### Live round 3: sessions 1–2 again (check, not blind) and 5–6 (16 fresh held questions), `rfx-step6h2`, 6 trials per arm (2026-11-29, 23:18–23:27 EST)

`results-sessions/sonnet55-zig-tests3`. Sessions 1–4 kept their questions when 5–6 were
added (`generate-tests --sessions 6`).

| sessions | arm | acc | cost vs A | weighted vs A |
| --- | --- | --- | --- | --- |
| 1–2 (check) | A | 0.927 | 1.00× | 1.00× |
| 1–2 (check) | L | 0.917 | 0.93× | 0.91× |
| 1–2 (check) | S | **0.997** | **0.66×** | 0.62× |
| 5–6 (fresh) | A | 0.978 | 1.00× | 1.00× |
| 5–6 (fresh) | L | 0.977 | 1.03× | 1.03× |
| 5–6 (fresh) | S | **0.994** | **0.76×** | 0.73× |

**D5 met on the fresh sessions** (0.76× at +0.016). The check: S now scores 1.00 on
`identity` and `inverse` (A 0.47 and 0.41). S tied or beat A on all 32 questions.

**Pooled, every held session on `rfx-step6h2`** (sessions 1–6, 36 sessions per arm): S
0.994, A 0.953, L 0.951; S cost 0.66× A (API-equivalent $17.80 vs $26.42), L 1.02×.
**Zig: D5 met** (rounds 2 and 3; round 1, before the compile-time fix, did not).
Arm L (ZLS 0.17.0) made 0 LSP calls in all 108 sessions.

## Step 7: Python, a second corpus (rich, started 2026-12-08, 2.5.0)

Why: Python missed D5 on click (pooled 0.89× A's cost at +0.023, 2026-12-01), and only 1
fresh click question was left, so no fix could be scored blind. A second corpus gives
fresh held questions. It also gives the first MCP numbers outside Rust: `find_references`
lists `at` / `tests` since 2.5.0 (D1 win on Rust, 2026-12-07).

### Corpus (2026-12-08)

`Textualize/rich` v15.0.0 (`6ac483c`; `benches/efficacy/repos.md`): 38.5k lines in
`rich/` (data tables included), 956 pytest tests, 4.0 s. The keys' venv pins the
`poetry.lock` versions of pygments (2.19.2) and markdown-it-py (3.0.0): newer ones fail
8 rendering tests. Chosen over `pallets/jinja` 3.1.6 (14.4k lines, 909 tests, 1.8 s):
jinja compiles templates to Python and runs the generated code, so template data, not
names or calls, chooses its tests: the case the `likely` study (step 6f) found no rule
for. rich is ordinary class code whose calls run under console settings, like click's
`Context` settings. No Python rule was tuned on rich.

### Gates, stated before any rich score (2026-12-08)

- **Offline (blind first score, 2.5.0 binary):** the tests walk (`score_ml_walk.py`) on
  every rich probe with tests, and per half. The L3 gate of step 5 applies: walk recall
  ≥ 0.90. click's held score was 0.871.
- **Live (deciding):** Sonnet 5.5, rich held sessions 1–2 (2 × 8 questions, probes with
  ≤ 60 key tests), 6 trials each (12 sessions per arm, as click's rounds). Arms: A (Grep), S (the `reflex`
  plugin, CLI) and Beager (MCP, eager schemas, `at` / `tests` listed). Arm L is left
  out: it made 0 LSP calls in every earlier round. D5 is judged for S vs A and for
  Beager vs A, each on its own; Python pooled with click is reported too.
- **Blindness for any fix:** rules are tuned on click and on the rich `tune` half only.
  rich held sessions 3 and later are not read per question until a fix is frozen; they
  are its blind score.

### Keys (2026-12-08)

`tasks/ml_tests_keys_rich.json`: all 147 candidates probed; 25 reach no test; 98 have
1–60 key tests (47 tune, 51 held; median 8.5), 24 more have over 60. `ml_keys.py`'s
Python locator now takes the last of two same-name definitions in one scope (pytest runs
only that one): rich's `test_console.py` defines `test_soft_wrap` twice, which had
dropped 3 questions. Gate (`ml/check_tests_keys.py`, `RFX_TESTS_KEYS` names the file): 5
questions, 17 of 17 key tests printed the marker alone, 0 of 5 non-key tests did.

### Blind first score (2.5.0, offline, `score_ml_walk.py --max-tests 60`)

| rich half | probes | walk recall | F1 | likely-first F1 |
| --- | --- | --- | --- | --- |
| tune | 47 | 0.693 | 0.351 | 0.416 |
| held | 51 | 0.673 | 0.402 | 0.441 |

**The L3 gate (≥ 0.90) fails.** Causes, from a profile-hook tracer on the tune misses
(the real call stack at the target's first call; scratch `stackprobe.py`):
- **A method with no typed caller stops the walk.** `Progress()` runs `Progress.__init__`
  (`rfx refs __init__ --at rich/progress.py:1077` finds 0 uses); `rich_cast` fetches
  `__rich__` by `getattr`; `logging` calls `RichHandler.emit`; Console calls
  `renderable.__rich_console__(…)` on an untyped value.
- **The hub cut:** at `Console.print` (208 uses) only the tests that call it are kept,
  so tests that print through `inspect()` or `Live.refresh` are lost.
- An unpacked `NamedTuple` is untyped: `for text, style, control in buffer` in
  `Console._render_buffer` left `style.render(…)` unbound (`get_ansi_codes`: 2 of 20).
- Smaller: `__call__` on an instance (`column(task)`), a `@property` read in a format
  string (`"{task.percentage}"`), receiver typing through `Text.split`.

### Live round 1: held sessions 1–2, 2.5.0 (2026-12-08, 22:24–22:36 EST)

`results-sessions/sonnet55-rich-tests1`; 12 sessions per arm, `--warm-tree`.

| arm | acc | cost vs A (median) |
| --- | --- | --- |
| A | 0.894 | 1.00× ($1.36 mean) |
| S | 0.872 | 0.74× |
| Beager | 0.876 | 0.82× |

**D5 not met** (cheaper, −0.02 accuracy). Losses: `get_ansi_codes` (A 0.42, S 0.26),
`rstrip` (0.89, 0.71), `ratio_reduce` (0.59, 0.47): agents trusted short, incomplete
walks and grepped little.

### Changes (branch `bench/python-corpus2`, binary `bench-rfx-stop`)

1. **Class hop** (`Spec::hops_by_class`, Python only; `walk.rs` takes the Rust
   trait-impl hop for it): a method with no sure use goes on from the functions that
   name its class. Before the possible lines, as for traits. A narrower variant (hop
   only when the method has no possible lines, or more than 24) was tried: rich tune
   recall 0.779, most of the gain lost (`__rich_console__` keeps its untyped calls).
2. **`NamedTuple` unpacking** (`py.rs` `namedtuple_item`): item `i` of an unpacked
   NamedTuple class is its field `i`'s annotation, in `for` targets and assignments.
3. **Python `guard_stop_words`** (keywords, common builtins): `and`, `not` were
   likely words.

| set | 2.5.0 recall / precision / median listed | class hop + NamedTuple + stop words |
| --- | --- | --- |
| rich tune (47) | 0.693 / 0.425 / 167 | **0.939** / 0.445 / 57 |
| click tune (17) | 0.806 / 0.446 / 8 | **0.923** / 0.447 / 19 |
| click held (25) | 0.833 / 0.601 / 9 | **0.981** / 0.546 / 18 |

Likely-first F1 with the stop words: rich tune 0.528 → 0.519, click held 0.592 → 0.609.
Walk time: mean 0.8 → 1.3 s, slowest 2.3 → 4.6 s. Lists stay long where Console's
renderable dispatch decides: `ratio_reduce` hops to every maker of a `Table` (384 tests
for a key of 8, which runs only when a table is wider than the console).

### Live round 2: held sessions 3–4 (blind), class-hop build vs 2.5.0 (2026-12-08, 23:20–23:55 EST)

`results-sessions/sonnet55-rich-tests2` (class hop) and `…-tests2-v250` (2.5.0, S and
Beager only; A is shared): the same 16 fresh questions.

| arm | build | acc | cost vs A |
| --- | --- | --- | --- |
| A | — | 0.863 | 1.00× ($1.51 mean) |
| S | 2.5.0 | 0.844 | 0.95× |
| S | class hop | **0.886** | 1.11× |
| Beager | 2.5.0 | 0.878 | 1.14× |
| Beager | class hop | 0.887 | 1.38× |

- **D5 not met by either build.** The class hop buys accuracy (S +0.042 on the same
  questions; `measure_renderables` 0.29 → 0.74) and costs ~17 % more (longer lists,
  more checking).
- Agents grep about as much as A with either build: the walk adds to grep here, it
  does not replace it.

### Check round on click (2026-12-09, Sonnet 5.5, sessions 1–2, 12 per arm)

`results-sessions/sonnet55-click-classhop` (class hop, with A) and
`results-sessions/sonnet55-click-v250` (2.5.0, S and Beager; scored with the same A in
`…-click-ctl2`). The same 16 questions.

| arm | build | acc | cost vs A |
| --- | --- | --- | --- |
| A | — | 0.944 | 1.00× ($0.63 mean) |
| S | 2.5.0 | 0.974 | 0.89× |
| S | class hop | 0.973 | 0.87× |
| Beager | 2.5.0 | 0.972 | 0.90× |
| Beager | class hop | 0.968 | 1.04× |

- S is unchanged on click. Beager costs more (`open_stream` $0.12 → $0.18,
  `split_arg_string`); one round, within the run-to-run spread seen before.
- **Byte check:** 1,425 non-Python walks (11 corpora): 1,423 byte-identical under the
  parallel run; the other 2 (nghttp2 `nghttp2_rcbuf_incref`, yamldotnet `GetProperty`)
  are identical when rerun alone, twice per build. The parallel load changed them, not
  the fix.

### Decision (2026-12-09)

Keep the class hop, NamedTuple unpacking and stop words (user, 2026-12-09: "check
click, then PR"). Rich: accuracy from below Grep to above it at ~17 % more cost; click
unchanged. **D5 is still not met on rich.** Open: the cost of long walks on
render-pipeline functions (`ratio_reduce`: 384 tests for a key of 8). The parity table
has a new column, class hops: Python yes, 10 gaps (every other language with methods).
### Compact walk text (2026-12-11, 2.6.0; branch `perf/compact-walk`, not merged)

**Why:** on rich held sessions 3–4, S's tool output per session was ~226K chars
(A ~223K): file reads 163K (A 195K), walk text 44K. A 384-test walk printed 20 KB,
60–75 % of it chain lines and far guards.

**Tried:** past `TEXT_COMPACT_MIN` (100) tests, a chain line only for the groups that
hold a likely test or call the target directly; every other test by file ("other
tests (N, by file; their chains are in --json)"); guarded calls 0–1 calls away, not
0–2. `--json` unchanged. Offline: walk text 0.47–0.93× per corpus on the walks over
100 tests (rich 0.54×, kotlinpoet 0.47×, jsoup 0.58×, commonmark 0.84×).

**Live, Sonnet 5.5, 6 trials per session (2026-12-11, 00:46–01:20 EST):** A shared,
the same questions for both builds. `results-sessions/sonnet55-{rich,tokio}-{compact,main}`.

| sessions | arm | `main` (2.6.0) acc / cost vs A | compact |
| --- | --- | --- | --- |
| rich held 5–6 (12 per arm) | S | 0.937 / 0.97× | 0.937 / 0.92× |
| rich held 5–6 | Beager | 0.928 / 1.07× | 0.930 / 1.06× |
| tokio tests (6 per arm) | S | 0.988 / 0.92× | 0.988 / 0.97× |
| tokio tests | Beager | 0.988 / 0.98× | 0.987 / 1.02× |

A: rich 0.911, tokio 0.988. **No measured win:** −5 % on rich S, +5 % on tokio S,
within the run-to-run spread; accuracy unchanged. Not merged. Spend: $117.

- Rich held 5–6 with 2.6.0: S 0.937 vs A 0.911 at 0.97× (D5 not met; cost).
- **A bad key:** `_parse_version` (rich `_unicode_data/__init__.py:31`), every arm
  0.11–0.16, the costliest question ($0.59–0.72). Its only caller, `load`, is
  `@cache`d: only the first test of the pytest run that calls `load` runs it, so the key
  (`test_card.py:29` + `test_unicode_data.py`) records test order, not what each test
  runs. Fixed below.

### Keys behind a cache (2026-12-11)

`ml_keys.py` leaves out a Python candidate that is cached itself or has a use in the
scope inside a cached function (`@cache`, `@lru_cache`, `@cached_property`,
`@cached`): its marker fires in the first test of the run that reaches it, so the key
records test order (`py_behind_cache`). `ml_keys.py prune` marks such probes in an
existing keys file (`skip: "behind a cache"`, tests moved to `pruned_tests`): 13 of
rich's 122 probes, none of click's. The rich sessions in `tasks/sessions.json` (a local
file) still hold them; rebuild that file before the next rich round.

Rich rounds rescored without those questions (per question, mean accuracy; cost summed
over the questions, vs A):

| round | questions | A acc | S acc / cost | Beager acc / cost |
| --- | --- | --- | --- | --- |
| held 1–2, 2.5.0 | 16 → 14 | 0.920 | 0.906 / 0.83× | 0.912 / 0.83× |
| held 3–4, 2.5.0 | 16 → 13 | 0.892 | 0.873 / 0.89× | 0.898 / 1.04× |
| held 3–4, class hop | 16 → 13 | 0.892 | 0.916 / 1.01× | 0.911 / 1.21× |
| held 5–6, 2.6.0 | 16 → 15 | 0.952 | **0.988 / 0.93×** | 0.979 / 0.99× |

The round-1 losses (`get_ansi_codes`, `get_html_style`, `get_character_cell_size`) were
these keys. With the class hop, S is more accurate than A in every rich round; D5 is
still not met (+0.024–0.036 at 0.93–1.01×).

## The setting check in Python (2026-12-18, 2.8.4dev, offline)

The readers of the setting check (`unset_tests` in `src/bind/walk.rs`) are a trait,
`Settings` (`src/bind/settings.rs`), reached through `Spec::settings`. Rust's reader
is `src/bind/rust/settings.rs` (the code that was inline in walk.rs), Python's is
`src/bind/py/settings.rs`. walk.rs keeps the graph and the path search. Two methods are
for Python only, and Rust keeps their defaults: `on_unset` (a word the library can
turn on by itself is no setting) and `setter_at` (the function a caller names for a
setter nested in another: a decorator's inner function). Rust walk output is byte-identical (ripgrep `tests_hard_probes`,
JSON and text).

What the Python reader reads:
- Guards (`py::guard_of` text): `if c.term`, `if c.term is not None`, `unless c.term
  is None`, `else of if not c.term`, `c.term and`, the parts of an `and` (of an `or`
  under a negation). A comparison, `in`, a `not` on the need side, a loop or a `match`
  needs nothing a test can name.
- Sets: a keyword argument, an attribute, a dict key, `setattr(x, "w", v)`, a
  command-line flag (`"--show-default"`), a parameter of the test (a fixture or a
  `parametrize` value). `None`, `False`, `0`, `""` and empty containers are off.
- Setters: a constructor that stores an argument (`self.term = term`) is called by its
  class name (`Cfg(1)`), and so is `__enter__` (`with Live(...)`); a setter nested in
  another function is the outer one (`result_callback`, not its `decorator`).
- `on_unset` (no setting): outside test files, examples, docs, `__main__.py` and `if
  __name__ == "__main__":` blocks, a parameter default or class attribute that is on,
  any keyword argument or string key (`kwargs.setdefault("prompt", True)`) that is on,
  and an attribute or local set in a constructor, a special method or a property to a
  value that is on. A copy of the same word (`w=w`, `"w": self.w`, `w = parent.w`) is
  not on. In test files, a fixture or setup method that sets the word.

What it failed on before those rules (each found on the corpora below):
- `"epilog": self.epilog` in `to_info_dict` made `epilog` "on" for every walk (the
  dict copies the setting): copies are not on.
- An `@click.group(chain=True)` in `examples/` made `chain` on: examples are not the
  library.
- `self._alt_screen = self.console.set_alt_screen(True)` in `Live.start`: counted as a
  library default, no test was ever left out; counted as a setter, the walk dropped
  `test_live_screen` (a key test), which runs `start` through `with Live(...)`. The
  `__enter__` rule keeps it.

Offline, keyed targets, `rfx refs NAME . --at WHERE --tests --json` before (origin/main
7cd8a2a) and after (this branch):

| corpus | targets | tests listed, sum | median | key tests kept | key tests moved to `unset` | targets where `unset` fired |
| --- | --- | --- | --- | --- | --- | --- |
| click cf19179 | 57 | 13,413 → 13,333 | 342 → 342 | 4,393 / 4,422 → 4,393 / 4,422 (recall 0.968 → 0.968) | 0 | 20 |
| rich 6ac483cb | 109 | 19,710 → 19,397 | 60 → 58 | 4,519 / 4,778 → 4,519 / 4,778 (recall 0.941 → 0.941) | 0 | 1 |

- click: the 20 targets lose the same 4 tests each (`tests/test_utils/test_echo.py:92`,
  `test_prompt.py:10, 34, 44`), which reach the hubs only through
  `ClickException.show` under `if self.ctx is not None`. The value-guarded hubs stay:
  `indentation` 425 → 421, `split_arg_string` 426 → 422, `stop` 333 → 333. Their
  guards read a `--help` callback's value, an env var and a captured stream, which no
  test text names as a setting.
- rich: `Control.home` (`rich/control.py:74`) 351 → 38, its 3 key tests kept (it runs
  only under `if self._alt_screen`, set by `Live(screen=True)`).
- Most words are no setting in these libraries: Python passes settings by keyword
  through many layers (`cls(callback=f)` in `click.command`, `Context(parent=self)`),
  so `on_unset` holds for most guard words of a hub. That is the cost of leaving out
  no key test.

Go is not done: its settings are keyed literals (`Cfg{Term: &b}`), functional options
(`WithX(v)`) and command-line strings that fzf maps to CamelCase fields, and its
`on_self` needs the receiver's name (`func (c *Cfg)`), which the trait does not pass.
