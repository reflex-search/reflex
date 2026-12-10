//! The routing rules: the text that tells an agent to search with Reflex, and which
//! command or tool answers which question. One row per rule, one cell per place an
//! agent reads it:
//!
//! | cell | where the agent reads it |
//! | --- | --- |
//! | `mcp` | the MCP server's `initialize` instructions, built from these rows ([`mcp_instructions`]) |
//! | `hook` | `plugins/reflex/hooks/routing.md`, which the SessionStart and SubagentStart hooks inject |
//! | `skill` | `plugins/reflex/skills/reflex/SKILL.md` |
//!
//! A cell is the exact text ([`Cell::Say`]) or the reason the place leaves the rule
//! out ([`Cell::Omit`]). A [`Rule`] has no default, so the compiler refuses a row that
//! leaves a cell out: a new rule is decided for every place at once.
//!
//! The wordings were measured: `why` says what each one changed, so a trim sees it
//! before it drops a sentence (`.context/AGENT_EDGE_RESEARCH.md`,
//! `.context/GREP_PARITY_RESEARCH.md`). Tests hold the files to the table:
//! `routing.md` holds every `hook` text and nothing else, and `SKILL.md` holds every
//! `skill` text (whitespace collapsed: the skill wraps its lines).

/// One cell of a [`Rule`].
#[derive(Debug, Clone, Copy)]
pub enum Cell {
    /// The exact text this place carries.
    Say(&'static str),
    /// This place leaves the rule out, and why.
    Omit(&'static str),
}

impl Cell {
    /// The text, if this place carries the rule.
    pub fn text(self) -> Option<&'static str> {
        match self {
            Cell::Say(text) => Some(text),
            Cell::Omit(_) => None,
        }
    }
}

/// What a rule is about. The MCP instructions give each topic one paragraph, in
/// this order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Topic {
    /// What Reflex is, and that it comes before grep.
    Identity,
    /// Loading deferred MCP tool schemas.
    Schemas,
    /// How a pattern matches.
    Matching,
    /// Which files are searched.
    Coverage,
    /// The automatic index update.
    Freshness,
    /// Which tool or command answers which question.
    Routes,
}

/// One routing rule.
#[derive(Debug, Clone, Copy)]
pub struct Rule {
    /// A short name, unique in [`RULES`].
    pub name: &'static str,
    pub topic: Topic,
    /// What the wording was measured to change, or that it was not measured alone.
    pub why: &'static str,
    pub mcp: Cell,
    pub hook: Cell,
    pub skill: Cell,
}

/// The routes to a single definition's callers and its tests: the MCP text leaves
/// them out with `REFLEX_MCP_AT_TESTS=0` (the benchmark's `Beager_noat` arm), which
/// also hides `find_references` `at` and `tests`.
pub const WALK_RULES: [&str; 5] = ["at", "tests", "guard", "setter", "past-50"];

const HOOK_IS_SHORT: &str = "routing.md is in the context of every session and subagent: it stays under 1500 bytes, and the skill has the rest";

/// Every routing rule, grouped by [`Topic`] in the order of the MCP paragraphs.
pub const RULES: &[Rule] = &[
    Rule {
        name: "identity",
        topic: Topic::Identity,
        why: "Says what Reflex is. Not measured alone.",
        mcp: Cell::Say("Reflex is the full-text code search engine for this workspace."),
        hook: Cell::Say(
            "Reflex (`rfx`) is installed: an index-backed code search CLI for this project.",
        ),
        skill: Cell::Say(
            "`rfx` answers grep questions from a trigram index, with symbol kinds and import links.",
        ),
    },
    Rule {
        name: "prefer",
        topic: Topic::Identity,
        why: "Routes the questions grep answers to Reflex first. The skill alone never fired (0 of 12 searches, 2026-11-10), so the hook carries this sentence too.",
        mcp: Cell::Say(
            "For any task that asks where code is, where a pattern occurs, where a symbol is defined or used, or who imports a file, prefer a Reflex tool over Grep, Glob, ripgrep, or shell grep: call Reflex first.",
        ),
        hook: Cell::Say(
            "For any task that asks where code is, where a pattern occurs, where a symbol is defined or used, or who imports a file, prefer `rfx` over Grep, Glob, ripgrep, or shell grep: run it through Bash first.",
        ),
        skill: Cell::Say(
            "For any task that asks where code is, where a pattern occurs, where a symbol is defined or used, or who imports a file, prefer `rfx` over Grep, Glob, ripgrep, or shell grep: call `rfx` first.",
        ),
    },
    Rule {
        name: "pitch",
        topic: Topic::Identity,
        why: "What a Reflex answer adds to grep's. Not measured alone.",
        mcp: Cell::Say(
            "It returns grep's data plus line context, symbol typing, and dependency links, instantly.",
        ),
        hook: Cell::Omit(HOOK_IS_SHORT),
        skill: Cell::Omit("the identity sentence names symbol kinds and import links"),
    },
    Rule {
        name: "schemas",
        topic: Topic::Schemas,
        why: "Claude Code defers MCP tool schemas: in 1.7.0, 14 of 16 sessions opened with a wrong argument name because no schema was loaded. The prefix follows REFLEX_MCP_TOOL_PREFIX.",
        mcp: Cell::Say(
            "Your harness may defer MCP tool schemas. If Reflex tools appear in a deferred-tools list, load them first: ToolSearch(\"select:mcp__reflex__search_code,mcp__reflex__find_references\").",
        ),
        hook: Cell::Omit("the CLI has no tool schemas to load"),
        skill: Cell::Omit("the CLI has no tool schemas to load"),
    },
    Rule {
        name: "whole-identifier",
        topic: Topic::Matching,
        why: "The default differs from grep's (substrings). Not measured alone.",
        mcp: Cell::Say(
            "Matching: search_code, list_locations and find_references match WHOLE identifiers, like grep -w: \"verify_csrf\" does not match \"verify_csrf_form_field\".",
        ),
        hook: Cell::Say(
            "Matches whole identifiers like grep -w; `--contains` = substring, `-i` = case-insensitive, `rfx query X --regex` = regex.",
        ),
        skill: Cell::Say(
            "Default: WHOLE identifiers, like `grep -w`. `rfx locations verify_csrf` does not match `verify_csrf_form_field`.",
        ),
    },
    Rule {
        name: "modes",
        topic: Topic::Matching,
        why: "The other three matching modes, named by the grep flag they copy. Not measured alone.",
        mcp: Cell::Say(
            "contains:true matches substrings (grep -F); search_code regex:true runs a regex (grep -E); ignore_case:true is rg -i.",
        ),
        hook: Cell::Omit("the whole-identifier sentence names `--contains`, `-i` and `--regex`"),
        skill: Cell::Say(
            "`--contains`: substrings (`grep -F`). `-i`: case-insensitive (`rg -i`). `rfx query X --regex`: a regular expression (`grep -E`).",
        ),
    },
    Rule {
        name: "brackets",
        topic: Topic::Matching,
        why: "A pattern ending in `)` or `>` can never match `\\b…\\b`, so the engine escapes it and runs it as a regex. Not measured alone.",
        mcp: Cell::Say("A pattern with brackets runs as an escaped regex."),
        hook: Cell::Omit(HOOK_IS_SHORT),
        skill: Cell::Say("A pattern with brackets runs as an escaped regex."),
    },
    Rule {
        name: "code-not-prose",
        topic: Topic::Matching,
        why: "Reflex matches the text of code, not its meaning. Not measured alone.",
        mcp: Cell::Say("Search for code, not natural language."),
        hook: Cell::Omit(HOOK_IS_SHORT),
        skill: Cell::Say("Search for code, not natural language."),
    },
    Rule {
        name: "zero-hint",
        topic: Topic::Matching,
        why: "A zero result names its cause (a substring count, an excluded tier). Not measured alone.",
        mcp: Cell::Say("A zero result carries a hint saying why."),
        hook: Cell::Omit(HOOK_IS_SHORT),
        skill: Cell::Say("A zero result carries a hint saying why."),
    },
    Rule {
        name: "path-argument",
        topic: Topic::Matching,
        why: "A path argument works as in grep since 2026-11-10. Not measured alone.",
        mcp: Cell::Omit("MCP tools take `file` or `glob`, not a path argument"),
        hook: Cell::Say("A path argument scopes the search, as in grep (`rfx locations X src/`)."),
        skill: Cell::Say("a path argument as in grep (`rfx locations X src/`)"),
    },
    Rule {
        name: "coverage",
        topic: Topic::Coverage,
        why: "\"Every tracked file\" made an agent trust a false zero; the text says ripgrep's defaults, which skip dot-directories.",
        mcp: Cell::Say(
            "Coverage matches ripgrep's defaults: not gitignored, not binary, not under a dot-directory (.github/, .githooks/ …); use grep for hidden paths.",
        ),
        hook: Cell::Omit(HOOK_IS_SHORT),
        skill: Cell::Say(
            "Like ripgrep's defaults: not gitignored, not binary, not under a dot-directory (`.github/`, `.githooks/`). Use grep for hidden paths.",
        ),
    },
    Rule {
        name: "locks",
        topic: Topic::Coverage,
        why: "Lock and generated files are indexed but left out of every search unless asked for. Not measured alone.",
        mcp: Cell::Say("Lock and generated files need include_locks / include_generated."),
        hook: Cell::Omit(HOOK_IS_SHORT),
        skill: Cell::Say(
            "Lock and generated files are left out unless asked for: `--include-locks`, `--include-generated`.",
        ),
    },
    Rule {
        name: "globs",
        topic: Topic::Coverage,
        why: "A glob with `/` is anchored at the root (gitignore rules), unlike most shells. Not measured alone.",
        mcp: Cell::Say(
            "glob follows gitignore rules: \"src/**/*.rs\" is anchored at the root, \"*.rs\" matches at any depth.",
        ),
        hook: Cell::Omit(HOOK_IS_SHORT),
        skill: Cell::Say(
            "Globs follow gitignore rules: `src/**/*.rs` is anchored at the root, `*.rs` matches at any depth.",
        ),
    },
    Rule {
        name: "freshness",
        topic: Topic::Freshness,
        why: "Sonnet 5 made 33 check_index_status calls before this paragraph, 0 after (2026-09-30). The MCP text follows the listing (Freshness).",
        mcp: Cell::Say(
            "The index updates itself before every call and is built on first use. can_trust_results: false means the update could not run; warnings say why.",
        ),
        hook: Cell::Say("The index updates itself."),
        skill: Cell::Say(
            "Do not run `rfx index` first. Every command builds a missing index and updates a stale one before it answers.",
        ),
    },
    Rule {
        name: "locations",
        topic: Topic::Routes,
        why: "Without it, agents answered \"where does X occur\" with 1.3–1.9K-char previews; with it, Sonnet 5's 12-question sessions cost 1.05× Grep's, not 1.19× (2026-09-30).",
        mcp: Cell::Say(
            "To list where something occurs, use list_locations: path and line only, the cheapest answer; preview:true adds each matching line.",
        ),
        hook: Cell::Say(
            "To list where something occurs, use `rfx locations X`: path and line only, cheapest (`--preview` adds the text).",
        ),
        skill: Cell::Say(
            "To list where something occurs, use `rfx locations X`: path and line only, the cheapest answer (`src/a.rs:4,128,193`, one line per file).",
        ),
    },
    Rule {
        name: "code-only",
        topic: Topic::Routes,
        why: "Code-only questions cost 0.64–0.69× Grep's only with this route and \"do not re-check\" (2026-10-29); 1.05–1.26× before.",
        mcp: Cell::Say(
            "For uses in code only (no comments or strings), use find_references; it drops those lines exactly, so do not re-check.",
        ),
        hook: Cell::Say(
            "For uses in code only (no comments or strings), use `rfx refs X`; it drops those lines exactly, so do not re-check (`--count` for the number).",
        ),
        skill: Cell::Say(
            "For uses in code only (no comments or strings), use `rfx refs X`; it drops those lines exactly, so do not re-check.",
        ),
    },
    Rule {
        name: "at",
        topic: Topic::Routes,
        why: "Folded into the tests sentence, it cost the impact sessions their `--at` use (16 of 16 → 0 of 16, 2026-11-12): both stay whole.",
        mcp: Cell::Say(
            "Callers of a function X, or what breaks if it changes: find_references with at:\"FILE:LINE\" (X's definition) lists only its uses.",
        ),
        hook: Cell::Say(
            "Callers of a function, or what breaks if it changes: `rfx refs X --at FILE:LINE` (its definition) lists only its uses.",
        ),
        skill: Cell::Say("Callers of the X defined at one line, or what breaks if it changes"),
    },
    Rule {
        name: "tests",
        topic: Topic::Routes,
        why: "Sonnet 5.5, Rust tests questions (2026-12-07): with the walk 0.80× Grep's cost, accuracy 0.948; without it 1.05×, 0.868.",
        mcp: Cell::Say(
            "Tests that run X: add tests:true; it walks the callers up to the tests in one call.",
        ),
        hook: Cell::Say(
            "Tests that run it: `rfx refs X --at FILE:LINE --tests` walks its callers up to the tests in one call.",
        ),
        skill: Cell::Say(
            "`rfx refs X --at src/a.rs:35 --tests`: one call walks the callers up to the tests",
        ),
    },
    Rule {
        name: "guard",
        topic: Topic::Routes,
        why: "\"Only if\" is the filter: \"when\" kept every listed test (tokio `globals` 1.0 → 0.27, Sonnet 5.5). Without \"returns at once\", agents read an early return in X as a guard (score 0.0 in 4 of 6 trials, 2026-11-17). The walk notes say it too (WALK_NOTE).",
        mcp: Cell::Say(
            "A test runs X only if it makes each guard on the way true; X runs even if it returns at once.",
        ),
        hook: Cell::Say(
            "A test runs X only if it makes each guard on the way true; X runs even if it returns at once.",
        ),
        skill: Cell::Say(
            "A test runs X only if it makes each guard true; X runs even if it returns at once",
        ),
    },
    Rule {
        name: "setter",
        topic: Topic::Routes,
        why: "Names the check for a guard's setting in place of a hand walk (2026-11-16). Not measured alone.",
        mcp: Cell::Say(
            "List the tests that set what a guard reads (find_references SETTER, tests:true).",
        ),
        hook: Cell::Say("List the tests that set what a guard reads (`rfx refs SETTER --tests`)."),
        skill: Cell::Say(
            "`rfx refs SETTER --tests` lists the tests that call what sets the value a guard reads",
        ),
    },
    Rule {
        name: "past-50",
        topic: Topic::Routes,
        why: "Sonnet 5.5 copied 104–135-test walk lists unchecked in 7 of 96 CommonMark answers (2026-11-28).",
        mcp: Cell::Say(
            "Past 50 tests, check each test's input against the guards before you list it.",
        ),
        hook: Cell::Say(
            "Past 50 tests, check each test's input against the guards before you list it.",
        ),
        skill: Cell::Say(
            "Past 50 tests, the walk has not checked what each test feeds in (`check before you list`)",
        ),
    },
    Rule {
        name: "lookups",
        topic: Topic::Routes,
        why: "The other questions: definitions, files, counts, importers. Not measured alone.",
        mcp: Cell::Say(
            "Use search_code for context or symbols, get_dependencies with reverse:true for what imports a file.",
        ),
        hook: Cell::Say(
            "Definitions: `rfx query X --symbols`. Files: `rfx query X --paths`. Counts: `rfx query X --count`. Importers: `rfx deps FILE --reverse`.",
        ),
        skill: Cell::Omit("the command table has a row for each, with `--json`"),
    },
    Rule {
        name: "fallback",
        topic: Topic::Routes,
        why: "With the schemas deferred, this rule decides adoption: without a Reflex-first fallback 2 of 72 trials used Reflex (37 of 72 with it). Pilots: this wording 8 of 12, \"only fall back to Grep/Glob if a Reflex tool fails\" 4 of 12 (2026-09-30).",
        mcp: Cell::Say(
            "If a Reflex tool fails, retry it once; only fall back to Grep/Glob after the retry also fails.",
        ),
        hook: Cell::Say(
            "If `rfx` fails, retry it once; only fall back to Grep/Glob after the retry also fails.",
        ),
        skill: Cell::Say(
            "If `rfx` fails, retry it once; only fall back to Grep/Glob after the retry also fails.",
        ),
    },
    Rule {
        name: "skill",
        topic: Topic::Routes,
        why: "Points a hook-only agent at the full command list. Not measured alone.",
        mcp: Cell::Omit("the MCP route has no skill"),
        hook: Cell::Say("The `reflex` skill has every command."),
        skill: Cell::Omit("this is the skill"),
    },
];

/// The freshness paragraph of the MCP instructions, which follows the listing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Freshness {
    /// The index updates itself and the index tools are not listed: the
    /// `freshness` row as it is.
    Auto,
    /// The index updates itself, but `[mcp] extra_tools` lists `index_project` or
    /// `check_index_status`: agents must be told not to call them after edits.
    AutoToolsListed,
    /// `--no-update`: the index tools are the only way to refresh the index.
    NoUpdate,
}

impl Freshness {
    fn text(self) -> Option<&'static str> {
        match self {
            Freshness::Auto => None,
            Freshness::AutoToolsListed => Some(
                "The index updates itself before every call and is built on first use: never call index_project or check_index_status after edits. can_trust_results: false means the update could not run; warnings say why.",
            ),
            Freshness::NoUpdate => Some(
                "This server does not update the index (--no-update): after edits, call index_project before you search. can_trust_results: false means the index is stale.",
            ),
        }
    }
}

/// The MCP server instructions: the `mcp` cells in table order, one paragraph per
/// [`Topic`]. `walk: false` leaves out [`WALK_RULES`].
pub fn mcp_instructions(walk: bool, freshness: Freshness) -> String {
    let mut out = String::new();
    let mut topic = None;
    for rule in RULES {
        if !walk && WALK_RULES.contains(&rule.name) {
            continue;
        }
        let Some(mut text) = rule.mcp.text() else {
            continue;
        };
        if rule.topic == Topic::Freshness
            && let Some(other) = freshness.text()
        {
            text = other;
        }
        if topic != Some(rule.topic) {
            if topic.is_some() {
                out.push_str("\n\n");
            }
            topic = Some(rule.topic);
        } else {
            out.push(' ');
        }
        out.push_str(text);
    }
    out
}

/// The guard rule of a tests walk, which `rfx refs X --at … --tests` prints after
/// the walk and MCP sends as its `note`: each front end appends its own command.
/// The `guard` row's `why` says why the words are these.
pub const WALK_NOTE: &str = "A guard is the condition a call runs under: a test runs the function only if it makes every guard on its way true; the function runs even if it returns at once. To keep those, list the tests that set what a guard reads: ";

#[cfg(test)]
mod tests {
    use super::*;

    const HOOK: &str = include_str!("../plugins/reflex/hooks/routing.md");
    const SKILL: &str = include_str!("../plugins/reflex/skills/reflex/SKILL.md");

    fn collapse(text: &str) -> String {
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    #[test]
    fn rows_are_named_once_grouped_by_topic_and_say_why() {
        let mut names = std::collections::BTreeSet::new();
        for pair in RULES.windows(2) {
            assert!(
                pair[0].topic <= pair[1].topic,
                "{} ({:?}) comes after {} ({:?}): the MCP text gives each topic one paragraph",
                pair[1].name,
                pair[1].topic,
                pair[0].name,
                pair[0].topic
            );
        }
        for rule in RULES {
            assert!(names.insert(rule.name), "{} is named twice", rule.name);
            assert!(!rule.why.trim().is_empty(), "{} says no why", rule.name);
            for (place, cell) in [
                ("mcp", rule.mcp),
                ("hook", rule.hook),
                ("skill", rule.skill),
            ] {
                match cell {
                    Cell::Say(text) => assert_eq!(text, text.trim(), "{}.{place}", rule.name),
                    Cell::Omit(why) => {
                        assert!(
                            !why.trim().is_empty(),
                            "{}.{place} omits with no reason",
                            rule.name
                        )
                    }
                }
            }
        }
        for name in WALK_RULES {
            assert!(names.contains(name), "WALK_RULES names {name}, no row");
        }
    }

    /// `routing.md` is the hook cells and nothing else: a sentence added to the file
    /// alone, or changed there alone, fails here.
    #[test]
    fn routing_md_is_the_hook_cells() {
        let mut said: Vec<(&str, &str)> = RULES
            .iter()
            .filter_map(|r| Some((r.name, r.hook.text()?)))
            .collect();
        // Longest first: a short sentence must not cut into a longer one.
        said.sort_by_key(|(_, text)| std::cmp::Reverse(text.len()));
        let mut rest = HOOK.to_string();
        for (name, text) in said {
            assert_eq!(
                rest.matches(text).count(),
                1,
                "routing.md must hold the `{name}` hook text once: {text}"
            );
            rest = rest.replacen(text, "", 1);
        }
        let left: String = rest
            .lines()
            .map(|l| l.trim_start_matches('-').trim())
            .filter(|l| !l.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            left.is_empty(),
            "routing.md says what no row says; add a row to src/routing.rs:\n{left}"
        );
        // Folded into one line, these routes cost the impact sessions their `--at`
        // use (16 of 16 → 0 of 16, 2026-11-12): each starts a line of its own.
        for name in ["at", "tests"] {
            let rule = RULES.iter().find(|r| r.name == name).unwrap();
            let text = rule.hook.text().unwrap();
            assert!(
                HOOK.lines()
                    .any(|l| l.trim_start_matches("- ").starts_with(text)),
                "routing.md: the `{name}` route must start a line"
            );
        }
    }

    #[test]
    fn skill_md_says_every_skill_cell() {
        let skill = collapse(SKILL);
        for rule in RULES {
            if let Some(text) = rule.skill.text() {
                assert!(
                    skill.contains(&collapse(text)),
                    "SKILL.md lost the `{}` skill text: {text}",
                    rule.name
                );
            }
        }
    }

    #[test]
    fn mcp_text_gives_each_topic_one_paragraph() {
        let text = mcp_instructions(true, Freshness::Auto);
        assert_eq!(text.split("\n\n").count(), 6, "{text}");
        for rule in RULES {
            if let Some(said) = rule.mcp.text() {
                assert_eq!(text.matches(said).count(), 1, "{}: {said}", rule.name);
            }
        }
        let without = mcp_instructions(false, Freshness::Auto);
        for rule in RULES.iter().filter(|r| WALK_RULES.contains(&r.name)) {
            assert!(!without.contains(rule.mcp.text().unwrap()), "{}", rule.name);
        }
        assert!(
            without.contains("so do not re-check. Use search_code for context"),
            "{without}"
        );
    }
}
