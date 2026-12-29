# Organic architecture: corrections made into structure

**Goal.** Build the structure; let the code grow around it. Each repeated correction
becomes a check (a table the compiler or a test holds to the code, a lint, a hook),
so the same class of bug cannot come back silently. The talk this comes from used the
image of a building with plants growing out of it. The image is an aid: take the
principle, not the picture.

The live list of open items is the "Organic architecture" section of `TODO.md`. This
file keeps the evidence: how each round was mined, what it found, and which check came
of it.

## Method (repeat it every few items)

1. **Sources.**
   - The user's own messages in every Reflex session: `~/.claude/projects/-home-brad-Code-personal-reflex*/*.jsonl`,
     records with `type: "user"`, text not starting with `<` (tool results and hook
     text), not `isMeta`, not the compaction summary.
   - The agents' admissions: assistant text with "I was wrong", "I missed", "I should
     have", "my mistake", "that was wrong" (subagents: `*/subagents/*.jsonl`).
   - Fix commits on `main`: `git log origin/main --no-merges --format='%h %ad %s'`,
     subjects starting `fix` or `revert`, read with their bodies.
   - Merged PRs: `gh pr list --state merged --search "merged:>=DATE"`.
2. **Sort** each correction and each fix into a class: what went wrong, not where.
3. **Score** each existing check: did its class come back after the check landed?
4. **Rank** new classes by evidence (count of fixes and corrections), not by taste.
   Hygiene with no traced bug goes to the bottom.

The user's messages hold few corrections (8 of 99 in round 2): the user judges
results, not code. Fix commits are the main record.

## Round 1 (2026-12-08, Reflex 2.4.0)

Sources: 205 user messages in 4 sessions (2026-10-25 – 2026-12-08; older sessions were
deleted), 7 subagent transcripts (~36 compiler errors), 193 fix or revert commits on
`main` since 2025-10-31, 68 merged PRs (1 review, 8 comments: no review record).

### Code classes

| # | Class | Evidence | Check | PR |
| --- | --- | --- | --- | --- |
| 1 | Features built for one language | 28 `fix(deps)` / `fix(refs)` commits; "why would we build something to be rust only" | Language parity table (`src/parity.rs`), each walk cell held to a probe | #76, #90 |
| 2 | Windows paths and line endings | 12 commits (`02fb4f7`, `037c9ed`, `734cf05`, `9721504`) | `IndexPath`, `clippy.toml` bans on `to_string_lossy` / `to_str` | #77 |
| 3 | Tool text, help and routing drift | ~10 commits (`f28a03f`, `67dbf2f`, `7aaf14e`) | One routing table (`src/routing.rs`) | #78 |
| 4 | Silent wrong answers | `6b28108` (unknown `lang` searched all), `60d5bf5`, `fdad8df`, `e1a2bf9`, `9423e9e` | "No silent widening" policy; `tests/ripgrep_parity.rs` | #79 |
| 5 | Clippy run too late | `9532a02` (27 errors at CI) | `scripts/agent-check.sh` as a Stop hook | #80 |
| 6 | Working dir taken for the index root | `9239357`, `4b73e65`, `6c0b17d` | `current_dir` ban; `cli::PATH_ARGS` | #82 |
| 7 | Output order between runs | `826ccde`, `7a5dbf5` | `tests/stable_output.rs`; `iter_over_hash_type`; sorted walks | #83, #85 |
| 8 | Panics | `c034367` (slice inside a wide char); 2 Windows stack overflows | `clippy::string_slice` in `bind/`; `tests/wide_chars.rs`; panic isolation in `rfx mcp` | #86, #94 |

### Process classes

| Class | Evidence | Check | PR |
| --- | --- | --- | --- |
| Hung background waits | 6 messages; 9 loops hung ~16 h; a `pgrep -f` loop matched itself | `scripts/wait-guard.py`, `scripts/wait-for.sh` | #81, #88 |
| Release trial and error | ~16 fix commits | Release dry run on PRs that touch release files; trigger test | #87, #91 |
| Unclear reports | ~8 messages ("I lost track") | Output style and memory notes | — |
| Cost assumptions | 4 messages | Memory notes | — |
| Misread requests | 3 messages | None found | — |

Hygiene, moved down (no traced bug): env-var table (done, #95, #97), `println!` and
`process::exit` bans (done, #94), `HashMap` iteration lint (done, #83), `unwrap` ban
(not done). Kept on design grounds only: the `bind` → `mcp` import (not done).

## Round 2 (2026-12-14, Reflex 2.8.1)

Sources: 99 user messages (sessions `7af05f06` and `fdcbec87`, which ran in
parallel), 11 admission phrases (6 real mistakes; the rest describe tests broken on
purpose), 23 fix commits on `main` since 2026-12-08, 45 merged PRs (#75 – #120), 4
releases (2.6.0, 2.7.0, 2.8.0, 2.8.1).

### Did each check hold?

| # | Class | After the check landed |
| --- | --- | --- |
| 1 | One-language features | Held. No feature built for one language. The walk probes found language bugs before users did (#93: NUnit/MSTest hooks, RSpec `before`). |
| 2 | Windows paths | Held for paths (0). One line-ending fix in a generated doc (`cbe2d9a`). |
| 3 | Routing drift | Held (0). |
| 4 | Silent wrong answers | **Came back 4 times.** `rfx serve` ignored unknown parameters and dropped unknown languages (#100); answers without `can_trust_results` (#106, #108); a parser change still answered `fresh` (#113). The policy covered the CLI and MCP only. |
| 5 | Clippy too late | Held. A shared target folder made the pre-push clippy fail twice on another checkout's build; caught now (#112). |
| 6 | Working dir | Held (0). |
| 7 | Output order | **Came back once** (#117): the tests walk took a crate root in `HashMap` order. The lint sees `for` loops only (TODO "Determinism"). |
| 8 | Panics | Held (0 panics). The stress tests found slow or wrong answers instead: #98, #103, #110, #114, #115, #119, #120. |
| — | Release trial and error | Held: 4 releases, 0 release fix commits. |
| — | Hung waits | Held (no hang). The user still asked "still waiting?" 3 times; once CI never ran because the PR conflicted with `main` (#103), and only a memory note covers it. |

### New classes

| | Class | Evidence | Proposed check |
| --- | --- | --- | --- |
| A | Front ends answer the same request differently | 5 PRs in 2 days: #99 (`index_project` and `POST /index` did not start the symbol pass), #100 (`rfx serve` lacked the input checks), #106 and #108 (answers without `can_trust_results`), #109 (`rfx deps --json` ≠ `get_dependencies`) | One table of operations × front ends (CLI `--json`, MCP, `rfx serve`); each row's front ends call one function; a test sends the same request to each and compares the answers |
| B | Work done twice, or already done | 3: a stale TODO entry sent a session to finished work (2026-12-11); `--at` on deep input recommended after #110 had fixed it; #115 and #116 fixed the same bug (#116 closed) | Before an item starts: open PRs and recent merges that touch its files; mark it in progress in `TODO.md` with the branch |
| C | The goal lost across compaction | 1: the round 1 plan lived only in chat; the compaction summary dropped "organic architecture"; from #98 on, follow-up bugs one at a time | This file, the `TODO.md` section, and a pointer in `CLAUDE.md` (loaded in every session, and again after compaction) |
| D | Shared machine resources | 2: `/scratch` full (another project's 349 GB target folder); checkouts sharing a target folder ran each other's builds (#112) | Disk: outside this repo. Builds: #112 detects it |

### Ranking (2026-12-14)

1. C (cheap; the cause of the drift).
2. A (most evidence).
3. B.
4. Open gaps from round 1: `string_slice` outside `bind/` (137 slices), no real
   fuzzer, the `bind` → `mcp` import, the `unwrap` ban, misread requests (no check).

## Round 3 (2026-12-16, Reflex 2.8.3)

Sources: 30 user messages (sessions `7af05f06` and `fdcbec87`, in parallel), 1
admission, 6 fix commits on `main` since round 2 (`fcec2c0`, `2cd7e06`, `b87e3a4`,
`6fecb54`, `b0d0ac3`, `d88df8c`), 9 merged PRs (#121 – #129), 2 releases (2.8.2,
2.8.3). Corrections in the user's messages: 2 of 30, both process.

### Did each check hold?

| # | Class | After the check landed |
| --- | --- | --- |
| 1 | One-language features | Held for features. But the parity `imports` cell is one `Yes` per language, and 4 fixes were import forms it could not see (class E). |
| 2 | Windows paths | **Came back once**, in test code: `b87e3a4` (#122), a test reading `src/cli/serve.rs` looked for `"\n}\n"`, which a `\r\n` checkout lacks. CI caught it on the PR. `IndexPath` covers paths, not text read from files. |
| 3 | Routing drift | Held (0). |
| 4 | Silent wrong answers | Held through A: `/stats` had no `can_trust_results`; the table found it, not a user (#129). |
| 5 – 8 | Clippy late, working dir, output order, panics | Held (0). |
| A | Front ends differ | Working. `GAPS` 8 → 4 in 3 PRs (#124, #127, #129). The table found the empty-page keys (#124) and `/stats` freshness. |
| B | Work done twice | No check built. Near miss: on 2026-12-16 the other session offered the `/stats` and `POST /index` gaps, which #129 had closed, from an old checkout; it saw #129 before it began. |
| C | Goal lost across compaction | Held: after a compaction this session resumed the next A gap. |
| — | Release trial and error | Held: 2 releases, 0 release fix commits. |
| — | Hung waits | Held (no hang). |

### New classes

| | Class | Evidence | Proposed check |
| --- | --- | --- | --- |
| E | Import forms read wrong in one language | 4 fix commits in 2 PRs: Python `import a as b`, Rust `use crate::{a::b, c::d}`, Zig multi-line `@import(`, Go raw-string paths (`fcec2c0`, #123); the Python stdlib list had 57 of CPython's 297 modules (`6fecb54`); Rust crate-root items and grouped submodules (`b0d0ac3`); `src/bin/`, `tests/` roots (`d88df8c`, #126). The other session is fixing two more now (`mod x;`, rich's package name). | Import forms as parity columns, each held to a probe, as the walk columns are (`tests/walk_probes.rs`): alias, group, multi-line, a stdlib module, a crate-root or package-root item. Each language decides each form (`Yes`, `Gap(why)`, `NotApplicable(why)`). Done 2026-12-18: `ImportForms` in `src/parity.rs`, 6 columns, `tests/import_probes.rs`; it found 2 gaps (Ruby `require_relative` outside a gem, PHP split group). |
| F | One rule written in several places | 4 PRs: the empty page built 8 ways (#124); the default page 100 in the CLI and serve, 200 in MCP, 100 in `search_ast` (#127); the freshness fields added by two copies, lowercase keys in serve only (#129); the stdlib list written twice (`6fecb54`). Each copy drifted. | For front ends: A's step 2, one function per row. Elsewhere no general check; a fix that finds a copy leaves one source. |
| G | Merge before every required job passed | 1: #122 merged while macOS was queued; a rerun job had left the check list, and the wait read the rest as green. | `scripts/ci-done.py`, the condition for `wait-for.sh`: head SHA, each `Test (os)` job of `ci.yml` named, `mergeable` not `CONFLICTING`; one test case per rule (`tests/agent_hooks.rs`). Also closes "A PR that conflicts gets no CI" (#103). Done 2026-12-17. |

Process: an unclear report (1: "I genuinely don't remember what we've done here",
when asked to ship a branch) and a misread request (1: "continue" after a terminal
crash was taken as "start the next item"). Both are memory notes.

### Ranking (2026-12-16)

1. E (most new evidence; class 1's fix, the parity table, shows the shape). Start it
   after the other session's import PR merges: it touches the same extractors.
2. G (cheap; closes an open TODO item).
3. A: the 4 gaps, then step 2, which also checks F for the front ends.
4. B.
5. Round 1 gaps (unchanged).

## Round 4 (2026-12-22, Reflex 2.8.4, `4c9c210`)

Sources: one session's transcript (the cloud session `c2b01560`, from 2026-12-21; the
other sessions' transcripts are on the user's computer and were not read), 8 fix commits
on `main` since round 3 (`f8c1945`, `5fd4040`, `ede806a`, `03fe9fb`, `e6b5357`,
`0086df8`, `5010977`, `b2d5581`), 12 merged PRs (#130,
#131, #133 – #136, #138 – #143), 1 release (2.8.4), 1 outside issue (#137). Corrections
in the user's messages: 1, process ("don't ask me again to merge on green").

New in this round: a probe, not only reading. 17 read commands, with and without
`--no-update`, ran in 12 repository states (no git, no commit, first commit, new branch,
moved HEAD, detached HEAD, worktree, subdirectory of a repository, renamed branch, saved
`--languages` with and without git), then again after an edit, an add and a delete. Each
answer was compared with the plain tree's.

### Did each check hold?

| # | Class | After the check landed |
| --- | --- | --- |
| 1, E | One language, import forms | Held. The import probes found 2 gaps before a user did (#135); both closed (#136). |
| 2 | Windows paths | Held (0). |
| 3 | Tool text drift | **Came back once:** the `gather_context` description said "default: all"; it gave 2 sections of 7. Found by hand (#143). `routing.rs` holds the routing sentences, not the tools' descriptions. |
| 4 | Silent wrong answers | **Came back:** `rfx stats` said 0 files on a fresh index (`ede806a`); a language the index leaves out gives a confident zero (class H, open). |
| 5 | Clippy too late | Held. An old local toolchain (1.97 against CI's 1.100) gave one false error in `bind/ruby.rs`. |
| 6, 8 | Working dir, panics | Held (0). |
| 7 | Output order, stable output | Held for order. MCP `gather_context` gave the checkout folder's name as the tree's `root`; the front-end table found it (#143). |
| A | Front ends differ | Done for the counted gaps: `GAPS` 4 → 0 in 4 PRs (#139, #140, #142, #143). #141 fixed a difference the table could not see (class I). |
| B | Work done twice | Held (0) with the check done by hand before each item. |
| C | Goal lost across compaction | Held, across a handoff to a cloud session and a compaction. |
| F | One rule in several places | 4 more copies became one function (`paths_only_result`, `count_result`, `analyze_summary_result`, `languages_or_saved`). |
| G | Merge before every job passed | Held: every merge on `GREEN`. macOS `CANCELLED` with no runner (#140) was seen and rerun. |
| — | Release, hung waits | Held (0, 0). |

### New classes

| | Class | Evidence | Proposed check |
| --- | --- | --- | --- |
| H | A reader judges the index by something other than what the last run wrote | 3 fixes in #130: the server runs did not save their languages (`f8c1945`); the freshness check read `config.toml` without the saved languages, so every answer stayed `stale` (`5fd4040`); `stats` counted the rows of git's current branch, 0 after `checkout -b` (`ede806a`). Open, all confirmed by the probe: `--ast --no-update` prints "Index not found for branch" on a fresh index (`check_index_freshness`); a repository with no commit logs a git error and runs a full index on every update; **`rfx index --languages rust`, then a search with `lang: "python"`: 0 results, `can_trust_results: true`, no `hint`** (the same with `languages` in `config.toml`; CLI and MCP). `zero_hint` does not know the languages. | The probe as a test (`tests/repo_states.rs`): each read command in each state gives the plain tree's answer and no warning. A new state is one function. Then the 3 open ones, and a zero over a left-out language says so. |
| I | A check passes without having looked | 4: `agent-check.sh` exits 0 in silence on a failure it already reported, read once as a pass (2026-12-21; the script has no test); `wait-for.sh` ended with `done` and no answer (`0086df8`); `ci-done.py` calls `gh pr view`, which a cloud session refuses, and says "not yet" until the deadline; the front-end table asks one request per row, on a fresh index with matches, so #141 and two `analyze` differences passed it. | `agent-check.sh` names the failure it skips, with a test; `ci-done.py` reads the REST API, and an error that is not "not yet" ends the wait; the table's rows get a zero and a stale case (the counts and paths have them). |
| J | A fact from outside the repository expires | 1 (#137, an outside report): the Anthropic default of `rfx ask`, `claude-3-5-haiku-20241022`, is retired, and OpenAI's `gpt-4o-mini` ends 2027-01-14. Not checked here against the providers' pages. | None yet (one case). The fix leaves one source for the default ids: they are written in `providers/mod.rs` and again in each provider. |

### Ranking (2026-12-22)

1. H (most evidence, and one confident zero is live).
2. I (cheap: two scripts and their tests).
3. A's rest: the two `analyze` differences and one function per list.
4. B, the class 7 hole, round 1 gaps (unchanged).

Outside the ranking, a user-facing bug: #137.

**H, done the same day.** The probe is `STATES` in `tests/stable_output.rs`, over its
list of every read command: 9 states, each compared with the same files without git, on
the fresh index and after an edit. Only `stats` (branch line) and `pulse model` (commit
date) differ, by design. The language zero needed its own test
(`tests/zero_result_hints.rs`), which found one more silent widening: `find_references`
accepted `file`, `include_locks` and `include_generated` and never read them.

**I, done the same day.** The front-end table's requests run in 3 trees (`State` in
`tests/front_ends.rs`: matches, zero, stale), and a state whose answer equals the one with
matches fails. That last rule found the first hole: the hotspots row had compared two
empty lists since it was added (the fixture had no hotspot). The stale tree found one bug:
5 CLI commands and `/query` named `index_project`, an MCP tool, in `action_required`; the
core now says `rfx index` and MCP translates. The two scripts have tests with a fake
`cargo` and a fake `gh`.

**A's rest, done the same day.** The four lists of `analyze` were written twice (MCP 310
lines, CLI 650) and had drifted twice (`warnings`, `filter`). `mcp::analyze_list_result`
is the one function; the CLI prints its text from that answer (about 740 lines less). Old
and new binaries were compared over 900 requests on 3 trees: the text changed only for
`--unused` with `--limit 0` and with an unknown `--sort`. Reading the CLI for it found
`--glob`, `--exclude` and `--force` accepted and ignored. `cli::flag_tests` now refuses a
flag nothing reads.

## Round 5 (2026-12-23, Reflex 2.8.4 + `e455424`)

Sources: the same cloud session's transcript since round 4 (the sessions on the user's
computer were not read), 7 fix commits on `main` (`06197f2`, `d5ed0f3`, `0006a25`,
`d43d5b2`, `deb5a99`, `9d7d466`, `ece53c7`), 4 merged fix PRs (#145 – #148), no release.
Corrections in the user's messages: 0.

New in this round, three probes:
- **Flags.** Every CLI flag was added to every mode of its command (690 cells) and every
  MCP argument to every mode of its tool (235 calls), on a small tree. A cell whose answer
  did not change was read by hand: 245 CLI cells, most harmless (`--pretty` on text).
- **Examples.** Every `rfx …` line in the docs, the skill and the help (161) was given to
  clap. One is wrong: `rfx deps … --limit 5` (`docs/DEPENDENCIES.md`, Use Case 6).
- **CI.** The jobs of the last 100 `ci.yml` runs (2026-12-12 – 2026-12-23).

### Did each check hold?

| # | Class | After the check landed |
| --- | --- | --- |
| 1, E | One language, import forms | Held (0). |
| 2 | Windows paths and line endings | **Came back, third time for line endings**, in test code: `every_flag_is_read` looked for `\n` in a source checked out with `\r\n` (`ece53c7`; before it `cbe2d9a`, `b87e3a4`). Each fix was for one file. |
| 3 | Tool text drift | One dead example in the docs (above); no check gives examples to clap. |
| 4 | Silent wrong answers | **Came back** as class K. |
| 5 – 8 | Clippy late, working dir, output order, panics | Held (0). |
| A, F | Front ends differ, one rule in several places | Done: the `analyze` lists have one function (#147). All of K's faults are the same in each front end: they are in the shared core. |
| B | Work done twice | Held, by hand. #149 (another session) touches `CLAUDE.md` only. |
| C, G | Goal lost, merge too early | Held (0, 0). |
| H, I | Index judged wrong, checks that do not look | Held (0 new). |
| — | Release, hung waits | No release; held. |

### New classes

| | Class | Evidence | Proposed check |
| --- | --- | --- | --- |
| K | An input is accepted, and a mode ignores it | Fixed since round 4: `find_references` with `file` and `include_*` (`06197f2`); `analyze` with `--glob`, `--exclude`, `--force`, `--sort` (`deb5a99`, `9d7d466`). Live, confirmed 2026-12-23: **(1)** symbols + `ignore_case`: `realmid` does not find `RealmId`, 0 results, `can_trust_results: true` (CLI, MCP, serve); **(2)** AST + `file`: results from every file (CLI, MCP); **(3)** `refs --tests --count` counts every use, not those in tests: 5 for 2 (CLI, MCP); **(4)** `refs --at --tests --count` prints `null` (CLI); MCP returns the walk; **(5)** symbols + `include_generated`: a zero with no hint, though the hint without the flag says to pass it (CLI, MCP, serve); **(6)** `limit` / `offset` with `at` or `tests` are ignored (more rows than asked, none missing). `every_flag_is_read` and `every_search_tool_reads_each_argument_it_accepts` see a flag nothing reads, not one a mode drops. | The probe as a test: a table of mode × input. Each cell says `Changes` (the answer on the fixture differs), `Refused`, or `NoEffect(why)`; a new flag or mode does not pass until its cells are decided. |
| L | macOS gets no runner | 17 of 110 macOS jobs were cancelled with 0 steps, 10 of them on 2026-12-22 and 23. #146 and #148 needed 2 reruns each; the user was asked for the third try both times. | `ci-done.py` names it (`NO RUNNER`, not `FAILED`), and a rule for how many reruns need no question. The user's decision. |

### Ranking (2026-12-23)

1. K (most evidence; three confident wrong answers are live).
2. Line endings: `*.rs text eol=lf` in `.gitattributes`. Tried on a clone with
   `core.autocrlf=true`: 302 `.rs` files with `\r\n` today, 0 with the line.
3. L (cheap; a decision first).
4. B, the class 7 hole, round 1 gaps (unchanged).

Outside the ranking: #137 (OpenAI's part ends 2027-01-14).

**L, the cause found the same day.** GitHub's own note on each cancelled job: "not acquired
by Runner of type hosted even after multiple attempts … capacity constraints, jobs
targeting macOS arm64 runners". It tries for 15 minutes and gives up: 13 of the 30
`macos-latest` jobs of 2026-12-22 and 23. `macos-15-intel` got a runner in 10 of 10 release
jobs (2026-12-14 – 17, before the worst days), also in the 2 runs where `macos-15` got
none. So the test job moved to Intel, and `ci-done.py` needs no new answer. What it
costs: no test runs on an Apple chip. Counting the reruns and asking for each one was the
wrong fix.

The first Intel job (#151, the same day) got no runner either; its rerun got one in 8
seconds and ran 26 minutes (the Apple-chip jobs ran 8 to 16). So Intel is not free of
the shortage, and it is slower. The user's rule: up to 3 reruns per PR without a question.

**K, checked the same day** (`tests/input_effects.rs`, 3 s). 33 modes, inputs read from the
tool schemas and from clap. The table found more than the probe: `--ast` dropped
`--regex`, `--contains`, `--symbols`, `-i`, `--exact` (now refused), `--context` and
`--dependencies` (now read). A look by hand found one more, older than all of them:
`--symbols --paths` left out each file whose first match is a comment, a trusted answer
(`paths_and_counts_are_those_of_the_rows`). Lessons:
- The fixture decides what the test can see. Several cells with no effect were a fixture
  with nothing to change (`sort` on one cycle, `regex` on paths, `exclude` on files
  without edges), not a harmless input. Look at each one before it gets a reason.
- "Changes" does not say "right": `the_dropped_inputs_give_the_right_answer` holds the
  values.

**K's rest, checked 2026-12-25.** `GET /query` is a front end of the table too (4 modes, 37 in
all; inputs from `cli::SERVE_QUERY_PARAMS`). No parameter was dropped: the 14 that change
nothing have the reason their CLI twin has. The one `GAP` row was real: `(source_file
(function_item) @a (function_item) @b (struct_item) @c)` over 1,500 one-line functions ran
past 15 s with `--timeout 1`; now 1.0 – 1.3 s. A check per file is not enough there: the
query cursor's progress callback stops it. A page said MCP takes `exclude_text`; it never
did (only `/query` does).

**Line endings, checked 2026-12-23.** The ranking above names `*.rs`; that was too narrow.
On a clone with `core.autocrlf=true`: 572 files with `\r\n` today, 265 with the `*.rs` line
(JSON, Markdown, YAML and the test corpus, which tests read too), 0 with
`* text=auto eol=lf`. That one line replaced five patterns. The `\r\n` handling in tests
stays: a Windows clone made before it keeps its files until git writes them again.

**The timing test, the same day.** `performance_test` runs one test at a time in CI: the
full-text query takes 5 to 6 ms instead of 11 to 14, the step 0.5 s instead of 0.3 (3 runs
each, a dev machine).

## Round 6 (2026-12-24, Reflex 2.8.4 + `d8c19e6`)

Sources: the same cloud session's transcript since round 5 (the sessions on the user's
computer were not read), 6 commits in 4 merged PRs (#151 – #154), no release. Corrections
in the user's messages: 1 ("isn't there something we need to fix with the macOS one?"; it
led to #151 and is in round 5's notes).

New in this round:
- **Every red CI job since 2026-12-01** (47 jobs in 33 runs), each with its cause from
  its log.
- **A starved machine.** The 62 test programs ran at once (14 at a time) on 2 cores. Only
  `corpus_test` failed, because `symbol_equivalence` or another program held the index
  lock of `tests/corpus`; cargo runs the programs one after the other, so CI cannot meet it.
- **The next Rust.** Clippy of 1.102 beta over all targets.

| Cause of a red CI job | Jobs |
| --- | --- |
| macOS got no runner (class L; one since the move to Intel) | 27 |
| A new Rust, a new advisory or a deprecated function; no change of ours | 8 |
| A test or a budget that measures the machine | 8 |
| `\r\n` in a Windows checkout (class 2, checked since #153) | 4 |

### Did each check hold?

| # | Class | After the check landed |
| --- | --- | --- |
| 1 – 8, A, E, F, H, I, K | | Held (0). Most have had one day since round 5. |
| 2 | Line endings | Held (0). The 4 Windows failures of December are all from before `eol=lf`. |
| B, C, G | Process | Held. |
| J | A fact from outside expires | **Came back** (below). #137 itself is checked: one table of model names. |
| L | macOS gets no runner | 1 of 11 Intel jobs (the first), rerun once. The last one (`main`, `d8c19e6`) got a runner that could not look up `static.rust-lang.org`; the run is green all the same, because the macOS job is `optional` (`continue-on-error`) in `ci.yml`. |

### Classes

| | Class | Evidence | Proposed check |
| --- | --- | --- | --- |
| J | A fact from outside the repository changes, and an unrelated PR pays | 5 events: `filetime::set_file_mtime` deprecated (2026-12-02, 3 jobs; closed 2026-12-04, when `Cargo.lock` was first tracked, `3b416fe`), `serde_json` advisories (2026-12-08, `main` and a feature branch), #137, Rust 1.101 (2026-12-24, 3 jobs of #154). Live: clippy 1.102 beta refuses 42 places (41 `unnecessary_to_owned`, 1 `large_unopt_stack_frames` at `src/cli/mod.rs:87`); 1.102 comes about 2027-02-04. `.cargo/audit.toml` still excuses two `quick-xml` advisories until 0.41; `Cargo.lock` has 0.42.0. | CI names its Rust version, so a new one arrives as its own PR. A weekly workflow, outside every PR, runs clippy with the beta and `cargo audit`; it fails on an excuse that nothing needs. `cargo audit` leaves the PR job. |
| M | A test measures the machine | 8 jobs: `wait-for` tests twice (2026-12-11, 13; fixed), `find_references` over its 30 ms budget 4 times (30.4 – 31.1 ms; 2026-12-11 twice, 14, 17), the full-text query (2026-12-23; fixed by one test at a time), the settled verdict (2026-12-24, fixed in #154; noted in TODO two days before). In 26 green runs of nearly the same code `find_references` took 14.1 – 27.9 ms: the runner makes a factor of 2. | A budget relative to the machine: a fixed reference job is timed beside each shape. `find_references` against `regex_getset` in the same run spreads by 1.36, not 1.99 (correlation 0.96, 26 runs). `performance_test` has 10 limits of the same kind. |

`main` was red in 12 of 84 finished runs since 2026-12-01, each time for L, J or M, never
for a fault of the merge. No step reads `main`'s run after a merge, so a real fault would
look the same, and a fault on macOS alone leaves the run green. Merges are safe from the
second: `ci-done.py` reads each job. First remove the false reds (J, M).

### Ranking (2026-12-24)

1. J: it has a date, and a new Rust stops every open PR at once.
2. M: 8 red jobs; the budget sits at the edge of what a slow runner gives.
3. K's rest, L's rest, B, the class 7 hole, round 1 gaps (unchanged).

**J, checked 2026-12-25.** The pin is in `rust-toolchain.toml`, not in `ci.yml`, so a
checkout, CI and the release have one Rust (round 4 saw an old local toolchain give a
false error). The beta refused 49 places, not 42: clippy stops at a target whose library
fails, and 7 in `tests/tracked_mode.rs` came after the first repairs. 48 are rewritten by
`clippy --fix`; the stack lint on clap's derived parser is allowed in `cli`, because an
attribute on the enum does not reach the derived code. `cargo audit` has no answer for an
ignored advisory that is gone; `scripts/stale-audit-ignores.sh` found both old ones. Not
covered: tests on the beta (clippy only), and lints in Windows-only or macOS-only code.

**M, checked 2026-12-25.** Source: the tables of 200 CI runs since 2026-12-02 (4 red, all
`find_references`). The p5 – p95 spread of the milliseconds is 1.7 – 1.9 for the shapes above 1 ms; of their
ratio to `regex_getset` in the same run 1.1 – 1.4. A limit of twice the median ratio fails in
none of the 200. What did not work:
- A reference on one core: with one core, or 3 busy ones, the searches took 2 – 4 times as
  long and it did not move. So the job is split over all cores: `find_references` then costs
  2.4 – 3.8 jobs on a quiet, a busy, a two-core and a one-core machine (18 to 80 ms).
- A reference job after each sample: the shortest searches took 2 – 4 times as long (cold
  caches, probably). It runs before and after the group.
- `regex_getset` as the reference: it is our code, so a change that slows all hides itself.

**The usual costs** come from a temporary job on 12 GitHub runners (6 CPU models, 72 runs in
two rounds). The milliseconds of a search spread by 1.7 – 2.2; its share of the reference job
of the shapes above 1 ms stays within 1.35 times the median. No limit failed in 36 normal runs or in 12 on two cores;
with 3 busy cores 2 of 336 did (`rare_ident`, `ci_regex`: 2 ms, not 0.2). Two lessons:
- The shares hold on GitHub's Linux runners only. The dev container's were 1.5 – 2 times as
  high, and 4 times for small queries (slow thread starts), so only CI enforces them.
- An index run waits for the disk: one took 255 ms, not 15, just after the job unpacked its
  files. The projects of `performance_test` are in `/dev/shm`; its index tests then spread by
  1.17 times the median. They no longer see an added fsync.

Proof (dev container, its own shares) with every search 2.5 – 2.7 times slower: the old limits caught 2 of 9 shapes, and none
of the 10 performance tests (their limits were 25 – 60 times the real time). The new ones
catch each shape above 1 ms in process at 2.7 times; at 2.5 one was just under its limit. Not covered: shapes under 1 ms (`zero_hit`,
`rare_ident`, `ci_regex`) fail only from about 1 ms, which still catches a fall to a full
scan; and a slowdown under 2 times.

## Round 7 (2026-12-25, Reflex 2.8.4 + `33e43bb`)

Sources: the same cloud session's transcript since round 6 (the sessions on the user's
computer were not read), 8 commits in 5 merged PRs (#149, #155 – #158), no release, no new
issue. Corrections in the user's messages: 0 (one question, "can you explain more what
class m is?": an unclear report). No CI job has failed since round 6. One day of history
holds little, so most of this round is live probes.

New in this round:
- **Damaged source.** 185 trees of 40 corpus files each, cut, doubled, or filled with wide
  chars, stray `\r` and open brackets; index, symbol pass and about 22,900 MCP calls (many
  `at` calls were refused: no definition on that line). 0 panics.
- **Extreme arguments.** 33,000 MCP calls with wrong types, numbers past 64 bits, odd
  patterns, globs and paths. 0 panics; 26,000 were refused with a reason; `gather_context` with `path: "/"` did not end (below).
- **Every `#[ignore]` test in `tests/` that CI does not run** (5 tests in 3 files).
- **A path outside the root** for each path argument.
- **MCP argument names and file names in the docs**: each one exists.

### Did each check hold?

| # | Class | After the check landed |
| --- | --- | --- |
| 1 – 3, 5, 7, A, E, F, H, I | | Held (0). |
| 4 | Silent wrong answers | **Came back** (below): two path arguments leave the index and answer `can_trust_results: true`. |
| 6 | Working directory taken for the root | Held. `PATH_ARGS` says from where a path is read, not that it must be inside. |
| 8 | Panics | Held under 56,000 probe calls. The missing fuzzer (round 1 gap) has no evidence for it. |
| B, C, G | Process | Held. The wait guard refused one `pkill -f` of mine. |
| J | A fact from outside expires | Held; the first weekly runs are due on Monday 2026-12-28. |
| K | An input that does nothing | **Rest found:** `--timeout` does nothing for the parse step of a symbol search (below). |
| L | macOS gets no runner | 0 of 10 runs. |
| M | A test measures the machine | Held (0), hours after it landed. |

### Classes

| | Class | Evidence | Proposed check |
| --- | --- | --- | --- |
| 4 | A path outside the index is answered | `rfx deps` and the PATH scope of `query` / `refs` / `locations` refuse it, each with its own code. `gather_context` / `rfx context --path` join it to the root (`src/context/mod.rs`): `/etc` is listed, and `path: "/"` with `structure` walks the whole disk (no answer in 8 s alone; past 60 s in a batch), which blocks `rfx mcp` for every later call. `rfx ask` uses the same function with a path the model picks (`src/semantic/tools.rs`; read, not run). `refs --at ../x.rs:1` reads a file outside the index, names it as the definition, and `--tests` answers "0 tests". | One function decides "inside the root" for every path a user or an agent gives; `PATH_ARGS` gets the MCP paths, and a test sends each row a path outside and wants a refusal. |
| N | A test that nothing runs goes stale | `tests/incremental_cross_version.rs` (3 tests: the last release reads and writes our cache) wants a program at `/scratch/cache/…`, a path of one machine; without it, it prints "skipped" and passes. With the 2.0.3 release from GitHub, 2 of 3 fail. By hand Reflex is right in both; the tests are old: they want `recent.2.*` where the update now folds into `delta.2.*`, and `stale` from a query that updates first. Both changes landed on 2026-09-29 and 30, so nobody saw it for about 3 months. Before: the `performance_test` command in `CONTRIBUTING.md` ran nothing (M). The other two pass: `updates_match_a_fresh_build_many_seeds` (633 s, debug) and `estimate_is_within_band_on_synthetic_corpus` (3 s). | A test refuses an `#[ignore]` in `tests/` that no workflow runs. The weekly workflow runs these 5, with 2.0.3 fetched from its release; a missing program is a failure, not a skip. |
| K | A time limit that is not looked at | `rfx query fn --symbols --contains --timeout 1` on this repository, just after an index run (debug build): 3.0 s, no error, `can_trust_results: true`. In `search_internal` the one check comes before `enrich_with_symbols`. A text scan is fast enough: 96 MB in 0.3 – 0.9 s, so the 30 s default is far away. | `tests/input_effects.rs` gets a symbol case beside the AST one; `TimeLimit` is checked per parsed file. |

### Ranking (2026-12-25)

1. 4, paths outside the index: a confident wrong answer, and one call can block the server
   (`gather_context` is listed only on request, so few agents see it).
2. N: 2 tests are already wrong, and they guard a cache that two versions of Reflex share.
3. K, the symbol search's time limit.
4. L's rest, B, the class 7 hole, round 1 gaps (unchanged).

**4 (paths), checked 2026-12-25.** `deps`, `context`, `--at` and the PATH scope all call
`IndexPath::given`. The MCP test reads the schemas, so a new string argument fails it until it
refuses `/` or is named as no path. Not covered: a symlink in the project that points outside
(`link/x.rs` counts as inside, because `follow_symlinks = true` indexes such files).

**N, checked 2026-12-25.** `weekly-tests.yml` runs the 5 tests (release build: 159 s and 3 s for
the two long ones, plus about 6 minutes to build). `scripts/fetch-old-release.sh` gets 2.0.3 and
checks its sha256; without it the 3 tests fail. `every_ignored_test_is_run_by_a_workflow` reads
the workflows for `cargo test --test NAME … -- --ignored`; one with a name filter does not
count. Clippy's `ignore_without_reason` wants a reason on each `#[ignore]`. Not held: the 6 in
`src/` (2 write docs, 4 print what they read).
- The repaired test found a live fault: `rfx clear` / `rfx index --force` just after an index
  run failed 6 times in 156, 0 in 279 after the fix (debug build, 0 – 160 ms between the two).
- A dead end: 2.0.3's own `rfx index` fails about 1 time in 4 on a cache whose compaction is due.
  It looked like our symbol pass; it is 2.0.3's compaction thread beside its `clear`. The
  tests write `last_compaction`, so none is due.

**K (time limit), checked 2026-12-26.** `enrich_with_symbols` takes the query's `TimeLimit` and
looks at it before each file it parses. What it parsed goes into the symbol cache before the
error, so the next try goes further (this repository, cold cache, `--timeout 1`, debug build:
1.5, 1.2 and 1.3 s with the error, then the answer in 0.5 s; the symbol pass ran beside it).
Not stopped: the parse of one file (as in an AST search), and a text search, which looks once
after its candidates are verified (96 MB in under 1 s). `find_references` does not count the
time it takes to name the callers.

## Round 8 (2026-12-26, Reflex 2.8.4 + `32bf37b`)

Sources: the same cloud session's transcript since round 7 (the sessions on the user's computer
were not read), 3 fixes in 3 merged PRs (#160 – #162), no release, no new issue, no failed CI job,
no correction in the user's messages. So this round is live probes (Linux, debug build).

New in this round:
- **Commands at the same time.** 5 workers and an editor on one index for 40 s, in 4 mixes (edits,
  `compact`, `index --force`, `clear`). About 770 commands succeeded; each text, symbol and
  location answer about files that never change was right. 8 readers failed beside
  `--force` or `clear` (below).
- **Import forms in small projects**, about 65 cases, each asked with `rfx deps --json`.
- **A first `rfx index` stopped halfway**, a full disk (tmpfs), and an index that another user
  owns.

### Did each check hold?

| # | Class | After the check landed |
| --- | --- | --- |
| 1 | Built for one language | The import columns hold what they probe, each in a project "with its usual build file". What they do not probe is below. |
| 4 | Silent wrong answers | **Came back**: the import graph (below). |
| K, N, 4 (paths) | | Held (0), one day old. |
| 2, 3, 5 – 8, A, B, C, E – J, L, M | | No new evidence. |

### Classes

| | Class | Evidence | Proposed check |
| --- | --- | --- | --- |
| 4 | An import of a project file is called `external`, or has no row | `deps --reverse` answers `dependents: []` with `can_trust_results: true`, and `analyze --unused` lists files that are used. The list is below. The warning for a language that resolves under 50 % counts `internal` rows only, so it stays silent. | More probes in `tests/import_probes/` (project shapes: no build file, config at the root and in a folder). And a check on the answer: an `external` import whose name is a file or folder of the project is reported in `warnings`. |
| O | An index that is cut off, or that cannot be written | **Stopped first run:** after `kill -9` (or a full disk) in the first `rfx index`, `rfx query` answers "Cache appears to be corrupted … Run 'rfx clear' followed by 'rfx index'" on every try (4 of 4). `refs` and `locations` fail with "Another indexer is already running", then heal after 1 to 3 tries. `deps`, `stats` and `rfx mcp` heal at once. **Read-only:** 6 read commands, with and without `--no-update`, all exit 1 ("attempt to write a readonly database"); `docs/mcp-tool-cheatsheet.md` and the changelog promise an answer with a warning. **Beside `--force` / `clear`:** "no such table: files", "corrupted", "Index not found", "Another indexer is already running" (8 readers). | One test runs each read command of `src/front_ends.rs` over each bad state of the index (cut off, read-only, being cleared) and wants an answer or a reason that is true. |

Import gaps, each seen in the answer:
- **TypeScript, JavaScript.** A `tsconfig.json` at the project root is not used for a file in a
  folder: `find_nearest_tsconfig` (`src/dependency_resolve.rs`) stops at the root before it looks
  there (2.0.3 has the same fault). The one test of an alias has its config in `web/`. No row for
  `export … from './a'` and `import a = require('./a')`. `./a.js` does not find `a.ts` / `a.tsx`.
  Not read: `baseUrl` without `paths`, `extends`, `references`, `jsconfig.json`, npm workspace
  packages, `"imports"` of `package.json`. `import('./a')` with a literal has no row; the docs
  say dynamic imports are left out, so that one is a decision.
- **Python.** Absolute imports resolve only with `pyproject.toml` / `setup.py` and an
  `__init__.py`. Nothing with `requirements.txt`, `manage.py` (Django's own layout), `tox.ini` or no
  config; nothing for a package without `__init__.py`, nor for a script that imports the file
  beside it. `from . import a` needs `__init__.py`.
- **Java, Kotlin.** Nothing for a Gradle project without `group` (Android apps have `namespace`),
  nor for a package outside the `groupId`. A `pom.xml` on one line is not read.
- **C.** `"u.h"` in `include/`, a path from the root, `<acme/u.h>` of the project. **Ruby.**
  `require 'foo/a'` for `lib/foo/a.rb`. **PHP.** `require __DIR__ . '/a.php'`, `include('a.php')`,
  `use` without `composer.json`. **Rust.** A dependency renamed with `package = `.
- Not a gap: Java static and wildcard imports. They failed only with my one-line `pom.xml`.

Not measured: how often each form occurs in real projects (the cases are small and made by hand);
C++, C#, Zig and Swift got one case each or none.

### Ranking (2026-12-26)

1. 4, the root `tsconfig.json`: the usual layout of a TypeScript project, and a small fix.
2. 4, the other TypeScript forms (re-exports, `./a.js`), then Python without a config file.
3. O: a stopped first run, then the read-only index.
4. 4, the rest of the import list, by language.
5. L's rest, B, the one-time `stable_output` failure, the class 7 hole, round 1 gaps (unchanged).

**4 (path aliases), checked 2026-12-27.** `find_nearest_tsconfig` looks in the root too. The new
probes (config at the root, importer in a folder; the nearest of two configs) run in TypeScript,
JavaScript, Vue and Svelte. They found a second fault: the Svelte reader never got the aliases, so
`@/x` was `external` with the config in any place. Still open: `baseUrl` without `paths`, `extends`,
`references`, `jsconfig.json`; a config without `paths` in a subfolder hides the root's aliases, as
in TypeScript unless it `extends` the root's.

**4 (TypeScript spellings), checked 2026-12-27.** `TS_FORMS` in `tests/import_probes/internal.rs`:
22 ways to write an import, 22 of the 25 first probes failed before the fix. `js_file_candidates`
is the one list of files a path can name, for relative and aliased imports. Order: a TypeScript
source before its compiled file, except for a JavaScript importer; `.d.ts` last, because beside an
`a.js` it only describes the code. Before → after, sources from npm, debug build:

| | internal rows | resolved | cycles | unused |
| --- | --- | --- | --- | --- |
| zod 4.0.0 (243 files, writes `./a.js`) | 268 → 366 | 0 → 366 | 0 → 24 | 101 → 8 |
| rxjs 7.8.1 (251 files) | 927 → 1,219 | 926 → 1,218 | 10 → 11 | 25 → 4 |

The 50 % warning did fire on zod before: an `internal` row that reaches no file is counted, an
`external` one is not. Not read: `export import a = require('./a')`.

**4 (TypeScript project setups), checked 2026-12-28.** `SETUPS` in `tests/import_probes/aliases.rs`:
one row per setup. `parsers::tsconfig` reads `extends` / `references` / `baseUrl`, the new
`parsers::js_packages` reads `package.json` and `pnpm-workspace.yaml`.

- A name is internal by its text (`@/*`, a workspace package, `#x`), or, where installed packages
  have names of the same form (`baseUrl`, `"*"`), only when it reaches an indexed file. So
  `reresolve` also reads `external` rows then, and writes the type.
- The digest holds what the JavaScript configs give, not their bytes: an extended config has any
  name, and `package.json` changes with each dependency.
- Held to `ts.resolveModuleName` (TypeScript 5) over Airflow 3.4.1's web app: 6,867 of 6,884
  imports the same, the other 17 are `.json` files. Reach a file: 1,212 → 4,092 of 6,988; cycles
  31 → 56; unused 485 → 299. JupyterLab 4.7.0's `galata` workspace: 91 → 235 of 635.
- Found on real code, not by the first probes: `rfx index` has the root `.`, and config paths were
  joined to it twice (the probes used the library, whose root was absolute; they now index both
  ways), and `"*"` took relative imports.
- Not done: which referenced config holds a file (`include`); every file gets the names of all.
