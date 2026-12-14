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
