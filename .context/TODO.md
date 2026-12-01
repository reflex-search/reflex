# Reflex TODO

**Last Updated:** 2026-11-09 (Reflex 2.3.1)

> **⚠️ AI Assistants:** Read the "Context Management & AI Workflow" section in `CLAUDE.md`.
> Update this file as you work. Keep it to LIVE work: open tasks, current policy, open
> follow-ups. Finished work belongs in CHANGELOG.md and git history, not here.

> **History:** the pre-2026-09 roadmap (MVP plan, per-module task lists, 2025 status
> summaries, old benchmarks) was removed on 2026-09-28 because it described an
> architecture that no longer exists. Read it with `git show fc8da6b:.context/TODO.md`.

---

## 🎯 Agent edge plan (2026-11-09) — IN PROGRESS, decisions D1–D8 made; Phase 1 done (1.1–1.6, musl targets added); D2 decided: the `reflex` plugin (CLI + skill + hook) is primary; arm L built (agents ignore LSP: L ≈ A) (branch `feat/agent-edge-phase1`)

Make Reflex a clear win over built-in Grep and the LSP tool for coding agents: code-only
capabilities (outline, symbol body, scope, impact of a diff, call graph, tests for X),
measured on three headline workflows, with a kill criterion. Spec, decisions (D1–D7)
and the checklist: `.context/AGENT_EDGE_PLAN.md`. It supersedes backlog §1 D (grep-parity
trimming) and absorbs backlog §2.

Open follow-ups (2026-11-10):
- [ ] `rfx refs X --at path:line` (MCP `find_references` `at`, hidden): built
  (`src/bind/`, Rust only), scored offline: site F1 0.989 tuning, 0.953 and 0.951 on
  two blind held-out sets (0.663 / 0.734 without `--at`). In the skill and the SessionStart hook. Live
  (2026-11-11): agents never pass `--at`; what moved cost was `[in f]` on every use and
  the `definitions` list (`d1ae6dc`). tokio explain, 3 vs 3 trials: S 0.82× A's cost,
  accuracy 1.000 (meets D5 on 1 workflow). Next: explain on ripgrep/reflex, Opus;
  impact routing (agent drifts to grep after `rfx locations`). AGENT_EDGE_RESEARCH.md.
- [ ] D5 status by workflow (2026-11-11, Sonnet 5.5): **explain** meets vs A (0.83×
  cost, 5 v 5 pooled); **impact** does not (S ≈ 1.13× A); **tests for a change** does
  not (tokio 3 trials: S 1.02× A cost, +0.015 accuracy; ripgrep 2 trials: 1.08×,
  +0.042). One question (`spawn_named`) decides the tests spread; S used `--at` on it in
  1 of 3 trials. D5 verdict is the user's.
  Update 2026-11-12: arm Lforce (LSP forced) measured; caller walk (`[in f:LINE]`) built.
  Explain met vs A and Lforce. Tests: vs Lforce met on tokio; vs A borderline on tokio
  (median 0.99×, +0.065; mean 1.005×), ripgrep 1.20×. Impact met by neither
  (1.08× A, 0.88× Lforce). AGENT_EDGE_RESEARCH.md.
  Fair baseline 2026-11-12 (`--warm-tree`, arm Askills = A with the default skill
  listing): explain 0.79×; impact 1.02×; tests (pooled n=11 v 8) 1.06× cost, +0.047.
  **1 of 3 workflows meets D5 → the kill criterion applies. Verdict is the user's.**
  2026-11-12: `impact` is biased (only unique names; 71 % of tokio fn names are
  shared). Wide key built (`impact_keys.py`, deprecation probe + don't-care probe) and
  the binder improved on it: `--at` sure precision 1.000 on tokio holdout, ripgrep and
  reflex; exact 16/24, 24/24, 24/24. Unseen tokio set (scored before reading): exact
  18/24, sure precision 1.000, recall 0.853. Live `impact-wide` (3 trials, unseen
  keys): A, Askills, S all 1.000 accuracy; S 1.01× A's cost, Lforce 0.85× at 0.925.
  Grep agents are already exact on these names, so impact-wide does not meet D5
  either on Sonnet. Haiku 5.5 (3 trials): S 0.63× A's cost, 0.45× turns, accuracy
  1.000 vs 0.986 (Askills 1.03×, 1.000): **meets D5 on Haiku**, no trial overlap.
  Binder tuning for impact stops here. AGENT_EDGE_RESEARCH.md.
  Haiku 5.5, 2026-11-13: explain 0.61× A's cost at 1.000 (met); tests not met
  (tokio 0.89× at −0.035, ripgrep 1.09× at −0.229: the walk answers "may run", the key
  is "did run"; S gave up mid-session until the stop line). **Haiku: 2 of 3 met.**
  Open: tests needs a did-run judgment (the condition on the path), not a longer walk.
  Design 2026-11-14 (AGENT_EDGE_RESEARCH.md "Tests design"): `--tests` walk in one call
  Hard ripgrep sets (2026-11-17, `tests_keys_hard.py`; set 2 is a holdout). Round 5
  (`32f562e`, API-equivalent cost): Sonnet S 0.932 vs A 0.863 at 0.81× (pooled A 0.902);
  Haiku S 0.856 vs A 0.907 at 0.63× (tokio +0.035 at 0.55×; hard sets −0.07/−0.12).
  Round 7 (2026-11-18, early exits as guards, guards per test group, `str::parse`, JSON
  `note`): Sonnet S 0.939 vs pooled A 0.902 at 0.75× (**met**); Haiku 0.834 vs 0.916 at
  0.43× (not met: ~1 session in 6 returns the whole walk list; normal sessions still
  ~0.04 under A). Open: Haiku's whole-list sessions and its guard filtering; `into` / `?`
  desugaring; keep "only if" in the guard sentence.
  Rounds 8–9 (2026-11-19, setter check: the walk leaves out tests that never set what a
  guard on every path needs; offline walk F1 0.600 → 0.742, recall 0.989 kept). Round 8
  hurt (agents trusted the shorter list: Sonnet 0.912, Haiku 0.795). Round 9 (`left out`
  says the walk checks no other guard; no `likely` when it marks every test): Sonnet
  **0.945 vs 0.902 at 0.77× (met, best so far)**; Haiku 0.816 vs 0.916 at 0.30× (not
  met: all 3 hard-set sessions return walk lists, 0.709). Open for Haiku: judge more
  guards in the walk (a parameter set by the caller's argument, `if enabled`; a method on
  the writer type, `supports_color`; `needs_match_granularity`).
  Round 10 (2026-11-21, walk10: parameter and variant guards, setter scoping, forwarders
  cost no level, binder fixes; offline walk F1 0.742 → 0.749, recall 0.989 kept): Haiku
  **0.867** vs 0.916 at 0.43× (best so far; tokio 0.904, hard 0.784: 2 of 3 hard-set
  sessions still return walk lists); Sonnet 0.920 vs 0.902 at 0.70× (met on cost; one
  `cross` answer under-filtered by hand). Open for Haiku: `supports_color()` (writer
  type), `needs_match_granularity`, tests in `cfg(loom)` files.
  Round 11 (2026-11-21, walk11: a local read from the settings needs its last field;
  a collection that must not be empty needs what its filler runs under, a cached field
  needs its method's `||`; outer conditions judged; default and wrapped-off values are
  off; offline walk F1 0.749 → 0.781, recall 0.989 kept): Sonnet **0.941** vs 0.902 at
  0.68× (best so far); Haiku 0.865 vs 0.916 at 0.25× (hard 0.826, was 0.784; tokio
  0.857, was 0.904: noise, no tokio walk changed). Open for Haiku: walk precision on
  tokio (`async_trace_leaf` 9 in 28, `set_thread_id` 18 in 48, `spawn_named` 2 in 15),
  tests in `cfg(loom)` files.
  Held-out check (2026-11-22, 39 ripgrep + 16 tokio new questions): walk8's setter
  check carries over (F1 0.496 → 0.595); rounds 10–11 barely do (+0.003 / +0.023);
  walk11 drops 23 key tests on 5 held-out questions. Walk12 (2026-11-22) fixed the
  worst: a second trait method of a hopped type had no callers (ripgrep held-out
  recall 0.892 → 0.944, F1 0.598 → 0.611; tuned set unchanged). Walk13: a field
  built from `let w = if COND {…} else { None }` needs what COND needs (the 3 `stats`
  losses; no key test lost on the 88 questions). `likely` regression fixed in walk24
  (2026-11-22): `likely` only past 50 walk tests (was 20); likely-first F1 set 2
  ripgrep 0.492 → 0.605, delta 0.248 → 0.276, old tokio 0.555 → 0.526.
  Fresh held-out sets (2026-11-22, AGENT_EDGE_RESEARCH.md "Fresh held-out sets 2 and
  3"): set 2 = 77 questions (ripgrep 32, tokio 17, delta 28) for checks; set 3 = 78,
  sealed until a final check. delta (`dandavison/delta` 0.21.2) is a new corpus no rule
  was tuned on. Walk14 on set 2: ripgrep recall 0.938 / F1 0.598, tokio 0.815 / 0.549,
  **delta 0.806 / 0.144** (median 201 tests listed for 12 right). Walk14 fixed a panic
  on a `…` in a guard (`last_name`). Walk18 (2026-11-22, "delta's settings in text"):
  flags and config keys in strings set a setting; delta 0.806 / 0.177, 0 key tests
  lost; other sets unchanged. Walk20 (2026-11-22): a variant built only in match arms
  is set by the string the code spells it with (`"box ul"`); delta F1 0.226, 0 lost,
  other sets unchanged. Walk22 (2026-11-22): a value derived from the setting itself,
  a declaration (`side_by_side: bool,`) and short clap flags (`"-s"`); delta F1 0.262,
  ripgrep set 2 0.605, 0 lost anywhere. Open: delta precision (most lists still 3× the
  key). `#[rstest]` functions are tests since walk23 (2026-11-22; set 2 unchanged, 5 key
  tests in set 3 to confirm at the final check). Set 3 final check (2026-11-23, `c279652`,
  AGENT_EDGE_RESEARCH.md "Set 3 final check"): walk14 → walk24 delta walk F1 0.277 → 0.396,
  likely-first ripgrep 0.545 → 0.642, tokio unchanged; set 3 is now used. Walk28
  (2026-11-23): 4 levels past the depth record sure calls for `unset` (list nothing);
  a function still cut there counts as reachable by any test. Fixes the 3 key tests
  `unset` dropped on `ansi_term_color_equality_key`; every other set unchanged. Open:
  `set_unified_format` loses 5 to a setting a delta feature turns on (`side-by-side` →
  `line-numbers`).
  with a trait hop and guard lines; test-marked `in` tags; `rfx refs SETTER --tests`
  for the tests that turn a guard on. Built 2026-11-16 (`feat/tests-walk`): offline recall
  0.973, F1 0.659 (was 0.615 / 0.564), largest answer 13.4 KB. Live round 1: Sonnet S
  0.88× A's cost at 0.939 vs 0.955, Haiku 0.64× at 0.890 vs 0.965: not met (no chain
  shown, hub cut a test helper, Haiku returned the whole list). Round 2 (chains, test
  helpers past hubs, `likely`): offline likely-first F1 0.80–0.82. Live round 2
  (`de35f58`): Sonnet S 0.990 vs A 0.954 at 0.98× (tokio +0.071 at 0.94×: met there);
  Haiku 0.918 vs 0.942 at 0.65× (ripgrep 1.000 at 0.85×; tokio −0.049 at 0.46×). Not met
  overall. Open: runtime-state guards no test body names (`globals`, `async_trace_leaf`).
  Opus 5.5 impact-wide (2026-11-13): S 0.83× A's cost, accuracy 1.000 vs 0.972 (grep
  arms miss part of `is_error` in 5 of 6 trials): **met**. Impact: Haiku and Opus met,
  Sonnet parity.
  Opus 5.5 explain (2026-11-14): S 0.82× A, 0.88× Askills, accuracy 1.000 everywhere.
  Table by model: AGENT_EDGE_RESEARCH.md "Standing by model".
- [ ] Arm L (LSP): built (L, Lnudge). On code-only questions the agent never called
  `LSP`, even nudged: L ≈ A. On tokio `explain` / `impact` (2026-11-11) L made 0 LSP
  calls again: L ≈ A, S 1.10× A, accuracy 1.000 in all arms. Still unmeasured: Opus, more than 1 trial. Results:
  `.context/AGENT_EDGE_RESEARCH.md`.
- [ ] **Multi-language binder and tests walk** (`.context/MULTI_LANGUAGE_PLAN.md`,
  approved 2026-11-23): one engine, a spec per language; levels L1 (`in` / `in_test`),
  L2 (`--at`), L3 (the tests walk). Step 0 done (2026-11-23, 2.3.1 dev): corpora fzf
  (Go), hono (TypeScript), click (Python) pinned; `benches/efficacy/ml_keys.py` writes
  tests keys (runtime probe, 40 questions per corpus) and callers keys (Go/TS type
  checker; Python runtime, a lower bound); gate passed (52 key tests run alone all ran
  X, 15 non-key tests did not). Baseline today: `--at` errors and `--tests` finds 0
  tests on these corpora. Step 1 done (2026-11-24, `277e54a`): `src/bind/`
  (model, Rust spec, walk); 938 Rust runs byte-identical, time ±0.3 %. Step 2 done
  (2026-11-24, `852aa10`): L1 (`in`, `in_test`, `--tests`) in 12 more languages
  (`src/bind/table.rs`; not Swift, Vue, Svelte); direct key tests found fzf 70/70,
  hono 117/118, click 67/67. Step 3 done (2026-11-24): Go L2 (`src/bind/go.rs`;
  `--at` site F1 1.000 on fzf and gin, plain refs 0.880–0.931; first blind gin score
  0.987) and L3 (guards and bound names behind the spec; walk recall fzf 1.000, gin
  0.982, blind first score 0.900; live Sonnet S 0.58× A's cost, D5 met on the 14
  clean questions: S 0.998, A 0.995, L 0.998). Before the next Go round: name
  `FuzzX` in the tests prompt. The setting check (`unset`) is still Rust only.
  Step 4 done (2026-11-25): TypeScript / JavaScript L2 (`src/bind/ts.rs`; hono
  `--at` site F1 tune 0.995, held 0.965 blind, plain refs 0.763–0.767) and L3
  (`describe` / hook setup code serves its tests; walk recall tune 0.843, held 0.872:
  **recall gate 0.95 not met**, the misses are run-time dispatch: class-field
  defaults, the `hc` Proxy, JSX tag lookup, `compose`). Live Sonnet, 6 trials: S
  0.84× A's cost, accuracy S 0.964, A 0.955, L 0.962 (1.01×): D5 met, narrowly.
  TS follow-ups: value-guarded hubs list every JSX test (`styleObjectForEach` 461
  for 41); `createApp` / `createHandlers` hit a tree-sitter-typescript 0.23.2 fault.
  Step 5 landed, **gates not met** (2026-11-25): Python L2 (`src/bind/py.rs`; click `--at` site
  F1 tune 0.919, held 0.928, plain refs 0.809; **blind first held recall 0.880, gate
  0.95 not met**, 0.966 after general fixes) and L3 (`walk_depth` 14, implicit dunder
  callers; walk recall held **0.808 blind first**, 0.871 now: **gate 0.90 not met**).
  Live Sonnet, 6 trials, 2 rounds: round 1 S 1.01× A, accuracy 0.966 vs 0.924;
  round 2 (subclass-dispatch fix) S 0.88× A, 0.973 vs 0.946: **D5 not met**
  (narrowly). Python follow-ups: a setting check for value-guarded hubs (`indentation`,
  `split_arg_string`, `stop`: 333–369 tests each), `__call__` dispatch
  (`ParamType.__call__` → `convert`), monkeypatched functions, untyped helper
  parameters (`_exit_code(cli, …)`).
  Step 6a (Java) done (2026-11-26): Java L2 (`src/bind/java.rs`; jsoup `--at` site
  F1 held **0.989 blind first**, 1.000 now; plain refs 0.885: gate met) and L3 (JUnit
  `@BeforeEach` hooks run for their class's tests; overloads chosen by argument types;
  Java-only `walk_depth` 12, `walk_functions` 900, `hub_by_callers`; walk recall held
  **0.979 blind first**: gate met; F1 0.501, slowest walk 14.5 s). Rust byte gate 0 of
  938 differ; Go, TS, Python scores unchanged. Live Sonnet, 2 rounds of 6 trials
  pooled: S 0.83× A's cost, accuracy S 0.967, A 0.946, L 0.938 (0.87×): **D5 met**
  (round 1 alone 0.91×). Next: Kotlin and C#. Java follow-ups: precision through
  `Evaluator.matches` and the token states (27 tests → 1,000+ listed); overrides only
  the JDK calls (`AbstractMap.entrySet`); a guard on a constant array of tag names
  (`inSorted(name, InBodyStartToHead)`) could add its strings to `likely`.
  Step 6b (Kotlin) in progress (2026-11-26): kotlinpoet 2.4.0 corpus, callers keys
  (one compile, every candidate `@Deprecated`) and tests keys (one marked test run)
  built and hand-checked; plain refs site F1 0.580 / 0.604; gates stated in the plan.
  `src/bind/kotlin.rs` done: held, blind: `--at` F1 0.995, recall 0.991; walk (≤ 60
  tests) recall 0.972, F1 0.925 (gates met; table in the plan). Byte gate 0 of 938,
  other languages unchanged, 1,594 tests pass. Live Sonnet 5.5, 2 rounds of 6 trials
  pooled: S 0.98× A's cost, accuracy S 0.976, A 0.981, L 0.965: **D5 not met**
  (round 2 alone 0.86×). Grep is cheap on kotlinpoet ($0.53 per 8 questions).
  Committed as 1216a7a. After it (uncommitted, 2026-11-26): Kotlin `likely` words
  through three Spec hooks (`type_words`, `guard_stop_words`, `guard_owner_words`):
  tune likely-first F1 0.818 → 0.864, held unchanged, byte gate 0 of 938, 1,595 tests
  pass. Round 3 on held sessions 3–4 (new questions): S 0.61× A's cost, accuracy 0.986
  vs 0.988; pooled over 4 sessions S 0.80×, 0.979 vs 0.983: **D5 still not met** (by
  0.004 accuracy; S's one loss is an agent adding `String`-overload tests the walk
  rightly left out). The callers' argument words for a guard on a parameter
  (`if (inline)`) were checked on paper and not built: the callers are `CodeWriter`,
  `TypeSpec`, `FunSpec`, which almost every test names.
- **done, D5 not met — Step 6c: C# `--at` and the tests walk** (`src/bind/csharp.rs`,
  uncommitted, 2026-11-26). Corpus YamlDotNet v18.1.0; keys from Roslyn
  (`benches/efficacy/ml/cskeys`) and an xUnit marked run. Held, blind: `--at` F1 0.970
  (plain 0.527), recall 0.968; walk (≤ 60 tests) recall 0.960, F1 0.552 (gates met).
  Byte gate 0 of 938, jsoup and kotlinpoet unchanged. Live Sonnet 5.5 round 1 (held
  sessions 1–2, 6 trials, arm L `csharp-ls` 0.28.0, 0 LSP calls): S 0.86× A's cost,
  accuracy S 0.973, A 0.971, L 0.969: **D5 missed by 0.01×**. The walk's weak point is
  precision: calls through `INodeDeserializer` / `ITypeInspector` add ~200 tests
  (`SkipThisAndNestedEvents`: 220 listed, 32 wanted, S's accuracy 0.80 vs A's 0.89). Committed as
  d67c10f. After it (uncommitted, `rfx-step6n`): the interface-dispatch rule (a call
  through an interface needs a test that names a type inheriting the target, unless a
  default builder creates one): held walk F1 (≤ 60) 0.552 → 0.624, recall 0.960 →
  0.959; byte gate 0 of 938; 1,601 tests pass. Round 2 (held sessions 3–4): S 0.65×
  at 0.895 vs A 0.925; pooled S 0.80× at 0.934 vs 0.948: **D5 not met**. The loss is
  agents passing a 169–315-test walk list through (2 of 6 trials per question) where a
  default-built visitor or inspector interface fans out. The rule committed
  2026-11-27; C# stops here with D5 not met. Not tried: a separate group, after the
  direct tests, for the tests only a default-built interface reaches (14 unused held
  probes left). Next: PHP (step 6d), then Ruby, C, C++, Zig.
- **done — Step 6d: PHP `--at` and the tests walk** (2026-11-27 – 28, committed
  bda801a). L2 and L3 met on held; D5 not met (accuracy up, cost at parity; plan step
  6d). The `check before you list` text past 50 tests is in force for every language.
- **done — Step 6e: Ruby `--at` and the tests walk** (2026-11-28 – 29, committed
  47f81bf). Corpus Shopify/liquid v5.14.0;
  keys from one traced minitest run (`ml/rb/rfx_probe.rb`): 104 callers keys, 86 tests
  probes with ≤ 60 tests. Arm L: ruby-lsp 0.26.3 (`plugins/lsp-ruby`). Held, blind:
  `--at` F1 0.901 (plain 0.714), recall **0.907: the L2 recall gate (0.95) failed**;
  hand check 5 of 5 real. After fixes (not blind) 0.953 / 0.962. Walk (dispatch rule,
  2026-11-29) held, blind: recall (≤ 60) **0.916, L3 met**, F1 0.678. 1,622 tests
  pass (`rfx-step6e1`). Live, Sonnet 5.5, 2 rounds × 2 held sessions × 6 trials
  (2026-11-29, 03:13–03:23 EST): S 0.950 vs A 0.902, L 0.890; S cost 1.03× A: **D5 not
  met** (accuracy up, cost at parity, as PHP and C#). The loss: walks of 300–800 tests
  through guards that read the template (`unknown_tag` 354 for 4; after it the agent
  used grep for the rest of the session).
- **done — Step 6f: C `--at` and the tests walk** (2026-11-29, committed b99fcfd).
  Corpus nghttp2 v1.71.0 (`lib/` + munit `tests/`). Keys: callers from clang's JSON AST
  by linkage (225 keys, 1,591 sites); tests from one `-finstrument-functions` run (225
  probes, 166 with ≤ 60 tests); checks 17/17 and 5/5. Held, blind: `--at` site F1
  **1.000** (plain 0.994: nghttp2 names are unique), recall 1.000: L2 met; walk recall
  (≤ 60) **0.982**: L3 met. C guards (`switch … case` counts as an `if`); `guard_words`
  drops a member chain on a local that starts with `->`. 1,626 tests pass. Arm L:
  clangd 21.1.8 (`plugins/lsp-c`). Live, Sonnet 5.5, 2 rounds × 2 held sessions × 6
  trials (2026-11-29, 10:10–11:03 EST): pooled S 0.933 vs A 0.930, S cost 0.90× A;
  round 2 alone 0.82× at −0.002: **D5 not met** (accuracy at parity, cost 0.90×; the
  best step-6 result).
- **done (42fe012) — Step 6g: C++ `--at` and the tests walk** (2026-11-29, 2.3.1 dev;
  `src/bind/cpp.rs`). Corpus leveldb 2946558 (gtest). Held, blind (`rfx-cpp5`, 18:32
  EST): `--at` site F1 0.951 (plain 0.782), recall **0.947: L2 missed by 0.003**; walk
  recall (≤ 60) **0.952: L3 met**. After general fixes (the `#if` in an initializer
  list, the vexing parse, destructors, `std::pair`, class-scoped aliases; not blind):
  `--at` recall 0.989, walk 0.961. Arm L: clangd 21.1.8 in C++ mode. Live, Sonnet 5.5,
  2 rounds × 2 held sessions × 6 trials (2026-11-29, 19:04–19:24 EST): pooled S 0.881
  vs A 0.907, L 0.884; S cost 0.96× A: **D5 not met, accuracy below A**. The walk lists
  ~96 tests where the keys (tests that wrote enough data to compact) have 7–23.
- **done, D5 met — Step 6h: Zig `--at` and the tests walk** (2026-11-29,
  2.3.1 dev; `src/bind/zig.rs`). Corpus zigimg 319e40d (Zig 0.17.1; toolchain
  `/scratch/cache/zig-0.17`, ZLS `/scratch/cache/zls-0.17`). Keys from the Debug test
  binary's DWARF (callers) and a probed test runner (tests). Held, blind: `--at` site F1
  0.952 (plain 0.630), recall **0.948: L2 missed by 0.002** (every miss a `possible`
  line); walk recall (≤ 60) **0.990: L3 met**. After general fixes (not blind): `--at`
  recall 0.959. ZLS 0.17.0 (arm L) finds same-file references only and does not resolve
  `@import("zigimg")` from `tests/`. Live, Sonnet 5.5, 6 trials per arm (2026-11-29,
  22:55–23:27 EST): round 1 (`rfx-step6h1`) S 0.892 vs A 0.942, not met (the walk went
  through compile-time `const` initializers); fixed (general), then rounds 2–3
  (`rfx-step6h2`, held sessions 1–6): S 0.994 vs A 0.953, L 0.951, S cost 0.66× A:
  **D5 met** (fresh sessions alone: 0.58× at +0.037, 0.76× at +0.016).
- **stopped (2026-12-01) — the near misses of step 6.** D5 met: Rust, Go, TypeScript,
  Java, Zig. Not met (pooled S cost vs A, S − A accuracy): C# 0.86× −0.002, Kotlin
  0.88× −0.008, Python 0.89× +0.023, C 0.90× +0.014, PHP 0.95× +0.022, C++ 0.96×
  −0.026, Ruby 1.03× +0.072. Table and causes: MULTI_LANGUAGE_PLAN.md "Standing".
  Reopen only with a second corpus per language (fresh held questions). History:
  - C#: four binder fixes from round 3's losses (d15ece2, `src/bind/csharp.rs`; held
    walk recall ≤ 60 0.959 → 0.977, not blind). See MULTI_LANGUAGE_PLAN.md step 6c,
    "Round 3 losses". No fresh C# questions are left: a new round needs a second corpus.
  - C: round 3 (2026-11-30, held sessions 5–6): S 0.87× A at +0.026 accuracy. Pooled
    rounds 1–3: 0.90× at +0.010 (mean session cost 0.82×). S's tool output per session
    is about A's (81 vs 74 KB); S wins by taking fewer turns.
  - Walk trim (uncommitted, `src/cli/tools.rs`): with a `likely` list, only the likely
    tests keep their names in the text. Walk text −11 to −29 % per corpus; `--json`
    unchanged. C round 4 (held sessions 7–8, `rfx-step6j`): S 0.76× A at +0.023, **D5
    met for the round**; pooled rounds 1–4: 0.90× at +0.014, **D5 not met**. The trim
    is worth about 5 % of S's weighted tokens (estimate); session spread (0.50–1.25×)
    is far larger. See MULTI_LANGUAGE_PLAN.md step 6f, "Live round 4".
  - Same binary, 2026-11-30: Ruby round 3 S 1.21× A at +0.119 (pooled 1–3 1.03× at
    +0.072), PHP round 3 0.95× at +0.040 (pooled 0.95× at +0.022): **D5 not met**.
    Rust check 0.88× at +0.015 (old text 0.87×): no regression. Ruby's cost: weak walks
    on hub functions (`add_filters` 680 tests for 23) that S checks with grep and reads.
  - `likely` study on tune (2026-12-01): no static rule shortlists the wanted tests of a
    big walk in commonmark, liquid, YamlDotNet, nghttp2 or zigimg (input data chooses
    them). Ruby guards were built and reverted (likely-first F1 0.640 → 0.629, text
    +8 %, no fresh liquid questions). See MULTI_LANGUAGE_PLAN.md step 6f.
  - Kotlin round 4 and Python round 3 (2026-12-01, `rfx-step6j`): Kotlin pooled 1–6 S
    0.88× at −0.008 accuracy; Python pooled 0.89× at +0.023: **D5 not met**. Kotlin's
    loss is a walk recall gap (`addFileComment`: 6 `TaggableTest` tests missed). Fresh
    held questions left: Kotlin 2, Python 1, liquid 0, YamlDotNet 0.

---

## 📚 Pulse revamp: grounded, Stripe-grade docs site on Starlight (2026-09-25) — MERGED, items left

Plan: `~/.claude/plans/i-want-to-revamp-purrfect-stonebraker.md` (copy lands in
`docs/features/PULSE.md` at M7). Merged to `main` in PR #50; the **Left** items below
are still open.

Decisions (with the user, 2026-09-25):
- Two tabs: **Docs** (users: overview, get started, guides, CLI + API reference,
  changelog, glossary) and **Internals** (contributors: architecture, modules, dep map, health).
- Renderer: **Astro Starlight**. Node + npm deps are on-demand downloads (system Node
  reused when the major fits), never inside the rfx binary. `-o` = static HTML only.
  CI avoids `npm install`: prebuilt pruned runtime tarball (release asset, SHA-256 pinned).
- LLM: grounded writer on a complete no-LLM base; sentence-level citations; deterministic gate.
- Keep + rethink Map, Changelog, Glossary. Drop Timeline, Explorer, Onboard, wiki dump.
- Defaults: Reflex's Docs tab leads with the CLI (library opt-in via `[docs] public`);
  LLM cache key includes the model; ships as MINOR with a migration note.
- The JSON page bundle is the model/renderer seam; a native Rust renderer is the
  fallback if the M0a spike says no-go.

| # | Milestone | Status |
| --- | --- | --- |
| M0a | Renderer spike: template scaffold, synthetic bundles 100/1k/5k/20k, runtime tarball size, build time + RSS, go/no-go | completed (2026-09-26): CONDITIONAL GO → user chose Starlight design D (Rust renders all HTML, Astro lays out). `.context/PULSE_RENDERER_SPIKE.md` |
| M0b | Provider layer (`CompletionRequest`, JSON mode, error kinds, usage); content-addressed write cache (no snapshot id); executor (dry-run, budget, whole-run degrade, scoped force, prune); drop `postprocess_narration`; typed changelog slot; concurrency default 4 | completed (2026-09-26): `src/semantic/providers/wire.rs`, `src/pulse/write/{cache,run,provider}.rs`; e2e: re-index → 3/3 cache hits |
| M1 | Docs Model (`src/pulse/model/`), file roles, Linker, FactStore, slugs, `rfx pulse model --json`; port map/modules/changelog | completed (2026-09-26): `src/pulse/{model,extract,build}/`; Reflex: 12 pages, 0 broken links, 101 fixture + 31 test files kept out of modules |
| M2 | Starlight renderer replaces Zola: runtime modules, `pulse-runtime.yml`, template v1, `render/*`, `astro.rs`, `publish.rs`, `serve.rs`; delete Zola path | mostly done (2026-09-26): `render/{html,bundle,project}.rs`, `runtime.rs` (npm ci into `~/.reflex/pulse/runtime/<deps-hash>`), `publish.rs`, `serve.rs`, new `site.rs`; Zola/Pagefind/explorer deleted. Reflex: 438 pages, 5.5 s. **Left:** Node download, Pagefind sharding > 8k pages, page caps (prebuilt runtime done in M7) |
| M3 | Rust API reference: `src/parsers/api/rust.rs`, `api.db`, surface resolver, reference pages, clap CLI adapter, manifest entry points + capabilities | mostly done (2026-09-26): extractor, `api.db`, Rust surface (pub reachability, impl attach, `pub use` inlining), module/type reference pages, intra-doc links, clap CLI pages, `pulse.toml [docs]`. Reflex: 412 Docs pages (32 CLI), 0 broken links, model in 0.25 s. **Left:** manifest entry points + capability facts (moved to M5, where the writer needs them) |
| M4 | TS/JS, Python, Go extractors + surfaces; usage scan; markdown guide ingestion | in progress (2026-09-26): guides done (`build/guides.rs`, `build/links.rs`); language-neutral surface done; Python and Go reference merged 2026-09-26 (`parsers/api/{python,pydoc,go}.rs`, `extract/surface/{python,go}.rs`, `EXTRACTOR_VERSION` 5); TS/JS agent running; usage scan pending |
| M5 | Grounded writer: evidence packs, contracts, gate + claim guards, guides, how-tos, `--explain`/`--strict` | mostly done (2026-09-26): capabilities from imports, `model::evidence`, `build::evidence`, `write::{contract,gate}`, grounded prompt, `--explain`, write report. Reflex: 10/10 sections, 0 dropped. **Left:** concept guides + how-tos, critic, `--strict`, live eval harness |
| M6 | Changelog (release surfaces, API diff, `since`) + Glossary rework | changelog done (2026-09-26): `build/releases.rs` (tags, CHANGELOG sections, API delta via `git cat-file --batch`), release pages + index. **Left:** `since` per symbol, glossary rework |
| M7 | pulse-action, `pulse.yml` migration, eject, critic, eval harness, generic extractor, docs | in progress (2026-09-26): prebuilt runtime download (`runtime.rs`, `runtime.lock.json`, sha256 `DEPS_HASH`, `REFLEX_PULSE_MIRROR`), `rfx pulse runtime key/status/install`, `.github/workflows/pulse-runtime.yml` (5 platforms, smoke = `fixtures/smoke` + `scripts/smoke-check.mjs`), composite action `.github/actions/pulse` + `pulse.yml` migration, wiki/onboard/timeline removed, PULSE.md/README/CHANGELOG rewritten. **Left:** first `pulse-runtime` release, eject, `serve --dev`, critic, eval harness, generic extractor |

Known defects this fixes (found 2026-09-25): LLM cache key includes the snapshot
timestamp (`llm_cache.rs:44`) → CI never hits; `json_mode` never used; `postprocess_narration`
corrupts identifiers in JSON; TUI classified as HttpServer by filename (`onboard.rs`);
`/wiki/` links ignore `--base-url`; Mermaid/D3 from CDN; `tests/corpus` fixtures in nav;
failed Zola build still exits 0.

---

## 🐛 Open bugs

- **C# usings that do not resolve: 11.4 % of dotnet/runtime's** (2026-10-01, after
  aliases and `using static` were fixed). Mostly NuGet namespaces whose root a repo file
  also declares (`Microsoft.CodeAnalysis.Testing`, `Xunit.Abstractions`), so the NuGet
  exclusion (root namespace declared by no file) keeps them. Telling them apart needs
  `.csproj` `PackageReference`s.
- **C/C++ include resolution is 62–64 %** (dotnet, 2026-10-01). Includes are resolved
  beside the including file, then by a unique whole-segment suffix; there is no
  include-path search (`-I`, `target_include_directories`, compile_commands.json). PHP
  (98.9 % on laravel) and Ruby (97.1 % on rails) were fixed on
  `fix/package-import-resolution`.
- **`rfx analyze` (summary) takes 2.2 s on Kubernetes** since Go imports resolve (was 0.0 s
  on an almost empty graph). Each of cycles, hotspots, unused and islands loads
  `import_edges` (~420k package-expanded edges) on its own connection; load once.
- **Stale index, but no `can_trust_results: false`** — MCP fixed on `feature/auto-update`
  (every JSON-object answer carries it). Left: `check_index_status` with no index returns
  only `{status, action_required}`; `rfx query --count --json` returns `{count,
  timing_ms}`; array answers (`get_dependencies`, `get_dependents`, `search_ast`) and
  `get_transitive_deps` (a path-keyed map) have no place for it.
- **MCP `index_project` never spawns the symbol pass** (`rebuild_index`, `src/mcp.rs`
  ~L903); only `rfx index` and auto-update do. Symbol queries then parse on demand.
- **`src/watcher.rs` ignores `.gitignore` and reports only the first path of a rename.**
- **`rfx serve` defects** (found 2026-09-28 while rewriting `docs/API.md`; listed there
  under "Known limitations"):
  1. `glob` / `exclude` are unusable: declared as lists, the query-string parser cannot
     fill a list, so any value returns 400 "expected a sequence".
  2. Unknown query parameters are ignored silently, so `include_locks`,
     `include_generated`, `exclude_text` do nothing over HTTP (the lock-file zero `hint`
     still tells callers to pass `include_locks:true`).
  4. `POST /index` knows only 11 language names; `csharp`, `ruby`, `kotlin`, `zig` are
     dropped silently (and an all-unknown list indexes everything).
  5. Invalid regex and too-broad queries return 500 `IoError` instead of 400; the
     too-broad message says `--force` instead of `force=true`.
  6. Missing `q` / bad integer / bad boolean → 400 `text/plain`, not JSON.
  7. `kind=bogus` → zero results with a misleading `contains:true` hint.
  8. `/stats` language keys are capitalized, unlike the lowercase `language` field.

---

## 📐 Current policy (decisions still in force)

From the agent edge plan (2026-11-10): **the `reflex` plugin (CLI + skill + SessionStart
hook) is the primary route for Claude Code** (D2); `reflex-mcp` is for clients without a
shell. Docs recommend the plugin first. The skill alone does not fire: keep the hook.

From the 1.7.2 MCP correctness release (2026-09-22):

1. **Auto-update everywhere (decided 2026-09-29; replaces "honest staleness over
   auto-refresh" from 1.7.2 and the earlier in-process watcher plan).** Every command that
   reads the index updates it first when the freshness check says stale, and always waits
   for the update. No index → build it. Opt-out: `--no-update` on every command. Plan and
   decisions: `.context/AUTO_UPDATE_RESEARCH.md`. Shipped in 2.1.0.
2. **Stale always means `can_trust_results: false`**, including a zero-result search.
   Scope (did a changed file appear in the results?) only sharpens the warning text.
3. **Readers degrade, writers refuse.** Refuse only when a different released version
   owns the cache. Refusing on the schema hash alone breaks every upgrade. Since
   2026-11-09 (D8 in `AGENT_EDGE_PLAN.md`): servers take over an OLDER release's cache
   (an upgrade) and still refuse a NEWER one; the CLI takes over any version's.
4. **The symbol pass yields rather than holding the lock.** It stops at its next batch
   on a cancel sentinel, so `index_project` is never blocked for the whole pass.
5. **Text tier on by default** (`[index] text_tier = false` opts out), and exempt from
   `[index] languages`.

From 2.0.0 (2026-09-23):

- Dot-directories stay skipped unless `[index] hidden = true`; non-UTF-8 is decoded
  lossily; generated detection is by file name only.
- The dependency resolver's suffix match treats `_`/`%` literally.
- `find_references` count mode returns the count AFTER string/comment filtering;
  with `include_strings: true` it is the raw total.
- New symbol queries go into the language's `SYMBOL_QUERIES`, never a separate
  per-kind `QueryCursor` (one combined query per language per file).

From the grep-parity work (user decisions, 2026-10-27):

- `tools/list` shows six tools. `search_ast`, `gather_context`, `index_project` and
  `check_index_status` are listed only with `[mcp] extra_tools`; `--no-update` lists the
  two index tools. A tool `tools/list` does not show is never named as advice: with
  `index_project` unlisted, `action_required` and error text name `rfx index`.
- REF-219 (file-grouped rows for `search_code` / `search_regex`) is dropped: 0.1–0.9 % of
  reply text in current sessions (`.context/GREP_PARITY_RESEARCH.md`).

---

## 🔭 Open follow-ups

Issue #39 (Qt Linguist `.ts` parsed as TypeScript; fixed in #55): leave it open until
the reporter sends Unreal numbers.

Indexing and freshness:
- The 1 s verdict memo: in `rfx mcp` / `rfx serve`, an edit made within 1 s of the
  previous check can be missed by the next call (`REFLEX_FRESHNESS_TTL_MS`).
- **Nothing-changed gate not fully met** (incremental index, 2026-09-29): 0.19 s against a
  0.15 s walk (+30 %). Left: the meta.db commit (8 ms, `synchronous=FULL`, it writes
  "Last updated" and the branch row), fixed process costs, classify.
- Decide whether the first update after an `rfx index` should wait for the symbol pass
  that run spawned (~76 ms today; auto-update restarts a cancelled pass).
- An add or a delete through `update_paths` re-resolves every internal import (~90 ms on
  Kubernetes); a reverse index of unresolved/suffix-matched imports would make it local.
- `Indexer::update_paths` asks `git status` about the named paths only, so
  `branches.is_dirty` can stay `true` after every edit is reverted, until the next
  `rfx index`; meanwhile `rfx stats` can miss "Uncommitted changes not indexed".
- `symbol_cache::ensure_schema` treats a failed `pragma_table_info` read as an old
  schema (`unwrap_or(0)`): a query racing the background symbol pass right after
  `rfx index` can warn "Symbol cache schema outdated", drop the symbol cache and
  rebuild it. Seen once in 7 golden captures (2026-09-29).
- `latency_budget`: four shapes read +6 … +12 % over 12 runs (`rare_ident`, `ci_regex`,
  `mcp/regex_getset`; 10–325 µs), ranges overlapping; re-measure on an idle machine.
- The read pool is the indexing floor (3.4 s on Kubernetes, tree-sitter parsing every
  file for imports). A line-scan `#include`/`import` extractor needs an equivalence test first.
- Lexical `..` resolution instead of `canonicalize()` in `c.rs`/`cpp.rs` (resolves more
  includes; changes `rfx deps` output).
- Found during the incremental work (2026-09-29), not fixed (each changes output or
  needs its own decision):
  - The resolver-config walk ignores `[index]` include/exclude patterns (`PathPolicy`);
    kept for identical dependency rows.
  - `OpenIndex::posting_cap` is unused and the build-side cap is never applied.
  - Import resolution that reads the disk (`.exists()` in `rust.rs`, `canonicalize` in
    `c.rs`/`cpp.rs`/`zig.rs`/`ruby.rs`) can change without any indexed path changing; an
    update only sees it when a named path changes.
- `cleanup_stale` tail: instrumented, not yet measured on a large repo.
- `@generated` content marker (needs language persisted in the index). The same would let
  a Qt Linguist `.ts` file report `language: text` instead of `typescript`.
- Bytes-per-line minified guard (deferred; V4 per-line postings bound the cost).

Line filter (`src/line_filter.rs`, rewritten 2026-10-24) — what one line cannot tell:
- A block comment or a multi-line string that began on an earlier line: its inside
  counts as code (the match is kept). Fixing it needs the file, not the line.
- Not modelled: PHP heredocs, `$"…"` raw C# strings with `$$`,
  Rust format-string captures (`"{name}"`), HTML comments in Vue/Svelte templates.

Query latency:
- First symbol query after a re-index fills the symbol cache (Hearth `RealmId --symbols`:
  4 s cold, ~105 ms warm). Worth a background warm-up.
- The first `--symbols` call in a fresh process on a cache miss is ~60 ms (parser + query
  compilation, once per process).
- Count-mode result building (`verify`+`group` ~30 ms for 52k rows).
- Background symbol pass: once logged `128 file(s) parsed but not persisted: database is
  locked`. The single writer retries once; watch `rfx index status` `error`.

MCP:
- 1.7.0 item E: measure first-call correctness on a fresh Claude Code session with
  deferred tools, in a consumer project.

Tests:
- After a version bump, a `tests/corpus/.reflex/` left by an older build fails 70 tests
  (`corpus_test`, `query_early_termination`, …) with "this .reflex/ was written by
  reflex 2.3.0 …": `test_helpers` indexes through `Indexer::index`, which refuses another
  version's cache. Fix: the helper clears the fixture cache first, or builds in a temp
  dir. Workaround: `rm -rf tests/corpus/.reflex` (found 2026-11-09).
- `git::tests::test_is_git_repo` fails on a machine where `is_git_repo("/tmp")` is true
  (seen 2026-11-09 although `git -C /tmp rev-parse` says no repo); use a fresh temp dir.
- A skipped update over MCP leaves `action_required: null` (seen 2026-11-09 with a
  newer release's cache); the advice is only in `warnings`.
- `estimate_is_within_band_on_synthetic_corpus` is `#[ignore]` (builds the 30 MB corpus):
  `cargo test --release --test query_early_termination -- --ignored`.

---

## 🗂️ Backlog (not started)

### 1. Grep parity (priority)

**Goal: token parity or better with built-in Grep on Grep-like searches** (user decision,
2026-09-28). Do not route plain searches to Grep; make Reflex cheap enough for them.
Baseline (`.context/EFFICACY-2.0.3.md`): using Reflex costs 1.55–1.7× Grep's tokens, from
extra turns, not payload. Re-measure every step with `benches/efficacy/run-ref222.sh`
(~$6, 35 min on Opus 5.5); pass = token CI includes 1.0 or sits below it.

- **A. Keep the index fresh automatically.** Shipped in 2.1.0 (auto-update). Sonnet 5
  status calls 33 → 0; Opus 5.5 never made them.
- **B. Shrink the tool surface, then load it eagerly.** Shipped in 2.1.0: 17 → 10 tools,
  `tools/list` 44 KB → 10.6 KB, old names callable. Measured with `session_bench.py`
  (`AUTO_UPDATE_RESEARCH.md`): Sonnet 1.05× (12 q) / 1.11× (50 q), Opus 1.15× / 0.89×
  cost vs Grep. Opus drifted to grep after one preview-less `list_locations` in short
  sessions; re-measured 2026-10-25 (`GREP_PARITY_RESEARCH.md`): the drift is gone.
- **D. Close the gap left at equal turns (1.03–1.09×).** IN PROGRESS
  (`.context/GREP_PARITY_RESEARCH.md`). Merged in #56 (2026-10-25): `list_locations`
  grouped by file (`{path: [line, ...]}`, `REFLEX_MCP_GROUPED=0` = flat). Measured
  (Sonnet 5, investigate sessions): replies −45–54 %, cost 0.91–0.97× flat, 160/160 list
  answers exact after the "every matching line" wording fix. Not worth it: duplicate
  reply metadata (6–8 % of reply weight, <1 % of a session); file-grouped rows for
  `search_code` / `search_regex` (REF-219, 0.1–0.9 % of reply text; dropped 2026-10-27).
  Opus 12-question investigate sessions (2026-10-25, `main`): 1.02× Grep's cost, 1.10×
  its weighted tokens, Bash greps 11.1 → 1.1 per session; the rest is the fixed text
  (+5K tokens on every call). **Fewer listed tools** (2026-10-27, branch
  `feat/fewer-listed-tools`): 10 → 6 listed, fixed text 12,653 → 10,386 chars (−18 %).
  Measured (Sonnet 5.5, 18 sessions): eager 1.06× Grep's cost, deferred 1.06×, accuracy
  1.000; the fixed text (+4K tokens per call) is still the gap. **Hidden parameters**
  (2026-10-28, branch `feat/hidden-params`): `tools/list` 8,054 → 6,847 chars, −487
  tokens per call; the session effect is below the noise. Open:
  - `aware` / `aware-large` sessions (uses in code only, comments and strings left
    out; `session_bench.py`, warm-up on): Grep was exact and cheaper in both. On Rust,
    agents drop comment lines with `rg … | rg -v '^…\s*//'`; Reflex agents used
    `list_locations preview:true`, not `find_references` (GREP_PARITY_RESEARCH.md).
    With routing text (code-only questions → `find_references`, trusted): Reflex
    0.64–0.69× Grep's cost on `aware-large`, accuracy 1.000 (warm re-run, 1 trial);
    `investigate` unchanged (0 `find_references` calls, accuracy 1.000).
  - Import-graph questions for `aware` (who imports a file, transitive deps): need an
    answer key written apart from Reflex's resolver. Prototype on `tokio/src`: Reflex
    finds 304 of 417 edges (73 %); misses: `use` inside `cfg_*!` macro bodies, items
    imported from `lib.rs` / parent `mod.rs`, one module of a `{…}` group
    (GREP_PARITY_RESEARCH.md). Fix those first.
  - `search_regex` folded into `search_code` (`regex: true`, 2026-10-30): fixed text
    9,300 → 8,315 chars. Measured 2026-10-31 (`regex` sessions, Sonnet 5.5, 1 trial):
    eager 1.02× Grep's cost (1.06× with `search_regex`), accuracy 1.000; agents send
    fewer regex questions to Reflex (12 of 36, was 33). More trials only if adoption
    on regexes starts to matter.
  - Instructions trimmed (2026-10-31): call shapes and argument-name rules left;
    2,377 → 1,838 chars, fixed text 8,315 → 7,776 (−208 tokens per call). Measured
    2026-10-31 (`investigate`, Sonnet 5.5, 1 trial): adoption held (deferred 3 of 3),
    no wrong argument names, accuracy 1.000.

### 2. Capabilities (as parameters on existing tools — never new tools)

Every new tool adds schema tokens to every session, which works against section 1. Each
item below is a parameter or mode on an existing tool; measure its schema cost with B.

- **Enclosing symbol on every match** — a `scope` column (`fn handle_request`,
  `impl Indexer`) from the symbol cache spans. Aim: remove follow-up `Read` turns in
  comprehension tasks (REF-225 arm B made 46 `search_regex` calls, now `search_code` `regex: true`). Adds bytes per row;
  measure with the REF-225 design, not only REF-222.
- **Many patterns in one call** — `patterns: [...]` on `search_code`,
  one result block per pattern. Aim: fewer turns in multi-search comprehension work.
- **Co-occurrence** — files that contain all of A and B and none of C, optionally within
  N lines, as `search_code` parameters. Posting-list intersection makes it cheap.
- **Changed files only** — `changed_since: <ref>` (MCP) / `--changed`, `--since <ref>`
  (CLI), with the file list from `src/git.rs`. For review: "did my change leave callers?"
- **Callers of callers** — `depth` on `find_references` (1–3), built on the enclosing
  symbol. Aim: transitive "who calls this" in one call.
- Deferred until a test shows the need: file outline (a `search_code` mode with
  `symbols: true` + `file`); test locator (a test-path filter on `find_references`).

### 3. Other

- Advanced dependency path resolution: `package.json` workspaces, Cargo workspace members,
  Python virtualenv paths.
- One query across several indexed repositories (a `repo` column).
- `reflexd` background daemon.
- LSP adapter.

---

## 🏛️ Architecture decisions (short history)

1. **2025-10-31 — full-text, not symbol-only.** Reflex is a trigram-indexed full-text
   search engine. The symbol-only index found 1 of 8 occurrences of a name.
2. **2025-11-03 — no symbols in the main index.** `symbols.bin` was removed; symbols come
   from tree-sitter on the candidate files only.
3. **2025-11-09 → 2.0.0 — background symbol cache.** `rfx index` spawns
   `rfx index-symbols-internal`, which stores zstd symbol blobs in `meta.db`
   (`SYMBOL_FORMAT_VERSION` 3). Symbol queries read the cache first and parse misses on demand.
4. **2.0.0 — V4 trigram format, content-based freshness, tracked-file coverage.**
   See CHANGELOG.md 2.0.0 and `.context/BINARY_FORMAT_RESEARCH.md`.
