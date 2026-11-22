# Multi-language binder and tests walk — plan (2026-11-21, proposed)

Status: **proposed, waiting for approval.** No code is changed by this plan yet.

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
