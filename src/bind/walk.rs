//! The `tests` walk of `find_references` (`rfx refs X --at path:line --tests`): from
//! one function, walk its callers up to the test functions that reach it, with the
//! guard each call runs under, then leave out the tests that never set what a guard
//! needs (`unset`).

use crate::bind::cut::Cut;
use crate::bind::settings::{Rows, Settings, self_field};
use anyhow::Result;
use serde_json::{Value, json};
use std::path::Path;

use crate::mcp::{code_rows, definition_of, type_defs_in};
use crate::query::{QueryEngine, QueryFilter};

/// Most forwarders (`forwards`) a `tests` walk takes without a level.
const WALK_FREE_HOPS: usize = 64;
/// Levels past `Spec::walk_depth` that record calls for `unset_tests` and list nothing.
const WALK_SHADOW_DEPTH: usize = 4;
/// Most functions those levels take; the rest are cut (any test may reach them).
const WALK_SHADOW_FUNCTIONS: usize = 300;
/// Most lines of a forwarder's body.
const FORWARD_LINES: usize = 12;

/// Whether the function named on `path:line` only forwards to `callee`: each line of its
/// body calls it, or is a `let`, an `if`, a `match` or a brace (`Runtime::block_on`
/// boxes a large future, then calls `block_on_inner` either way).
fn forwards(root: &Path, path: &str, line: usize, callee: &str) -> bool {
    let Ok(src) = std::fs::read_to_string(root.join(path)) else {
        return false;
    };
    let call = format!("{callee}(");
    let mut depth = 0i32;
    let mut opened = false;
    let mut calls = 0;
    for (k, raw) in src.lines().skip(line.saturating_sub(1)).enumerate() {
        let t = raw.split("//").next().unwrap_or("").trim();
        if !opened {
            // The signature: up to the line that opens the body.
            if let Some(i) = t.find('{') {
                opened = true;
                depth = 1 + t.cut(i + 1..).matches('{').count() as i32
                    - t.cut(i + 1..).matches('}').count() as i32;
                let rest = t.cut(i + 1..).trim().trim_end_matches('}').trim();
                if !rest.is_empty() {
                    if !rest.contains(&call) {
                        return false;
                    }
                    calls += 1;
                }
                if depth <= 0 {
                    return calls > 0;
                }
            } else if t.ends_with(';') || k > 6 {
                return false;
            }
            continue;
        }
        if k > FORWARD_LINES + 6 {
            return false;
        }
        depth += t.matches('{').count() as i32 - t.matches('}').count() as i32;
        let structural = t.is_empty()
            || t.starts_with("#[")
            || t.trim_matches(|c| c == '{' || c == '}' || c == ')' || c == ';' || c == ',')
                .is_empty()
            || t.starts_with("let ")
            || t.starts_with("if ")
            || t.starts_with("} else")
            || t.starts_with("match ")
            || t.starts_with("else");
        if t.contains(&call) {
            calls += 1;
        } else if !structural {
            return false;
        }
        if depth <= 0 {
            return calls > 0;
        }
    }
    false
}

/// Most functions a `tests` walk visits (tests not counted).
pub(crate) const WALK_FUNCTIONS: usize = 300;
/// A function with more uses outside tests than this is a hub (runtime setup,
/// `block_on`): the walk keeps its uses inside tests and goes past only its callers in
/// test code (`bind::in_test_code`). ripgrep's `search_reader` (116 uses, 109 in tests) is not one: its 7 other
/// callers lead to the `SearcherTester` tests. Without a stop,
/// a tokio walk reached every runtime test and Haiku 5.5 gave up (2026-11-13).
const HUB_USES: usize = 40;
/// A walk that reaches more tests than this marks the likely ones (`likely`). Under it
/// the walk list is the better answer: `likely` named 1–6 tests of a 22–45 test list
/// and missed most of the key (ripgrep `build_global` 45 tests, F1 0.85 → 0.00 with
/// `likely`). Offline likely-first F1 at 20 → 50 (2026-11-22): tuned 0.790 → 0.822,
/// ripgrep held-out 0.557 → 0.648, set 2 ripgrep 0.492 → 0.605, delta 0.248 → 0.275,
/// set 2 tokio 0.592 same; old tokio held-out 0.554 → 0.483 (`push_back`, 16 tests, and
/// `from_histogram`, 25, lose a right shortlist). The same from 50 to 60.
const WALK_LIKELY_MIN: usize = 50;
/// Words of a guard that say nothing about what a test sets up.
const GUARD_STOP_WORDS: &[&str] = &[
    "self", "Some", "None", "let", "match", "else", "while", "true", "false", "unwrap", "is_some",
    "is_none", "is_ok", "is_err", "is_empty", "len", "as_ref", "clone", "into", "get", "new",
    "iter", "map", "and_then", "mut", "ref", "move", "return", "break", "continue", "for", "loop",
    "as", "dyn", "impl", "await", "async", "unsafe", "unless",
];

/// The words of a guard that a test can set up: not a name the caller binds
/// (`bound`), not a module path segment (`hir::`), not a method called on a bound name
/// (`stepper.next`), not a [`GUARD_STOP_WORDS`] word. Offline (24 questions, 2026-11-17):
/// likely-first recall 0.802 → 0.912, F1 0.702 → 0.681; the lists lost were ones that hit
/// by chance (`offset`), the ones removed sent agents to 0 (`stepper`, `min`, `max`).
/// Following `let NAME = VALUE` to VALUE's words was tried: recall 0.870 (it pulled in
/// `Match`, `TSeq`, `trim_ascii` from locals no test sets).
fn guard_words(g: &str, bound: &std::collections::HashSet<String>) -> Vec<String> {
    let b = g.as_bytes();
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    let mut out = Vec::new();
    let mut i = 0;
    // Where the last word of a chain on a C local ended (`frame->hd`): its next member
    // (`.type`) is the local's data too. nghttp2's `switch frame->hd.type` made
    // `type` a likely word (2026-11-29).
    let mut chain_end: Option<usize> = None;
    while i < g.len() {
        let rest = g.cut(i..);
        let len = rest.find(|c: char| !is_word(c)).unwrap_or(rest.len());
        if len == 0 {
            i += rest.chars().next().map_or(1, char::len_utf8);
            continue;
        }
        let w = rest.cut(..len);
        let chained = chain_end.is_some_and(|e| matches!(g.cut(e..i), "." | "->"));
        let path = rest.cut(len..).starts_with("::") && !w.starts_with(|c: char| c.is_uppercase());
        // `x.w` with `x` bound: the receiver is a local.
        // C `x->w` too; not PHP's `$x->w` (its bound names have no `$`).
        let arrow = i > 1 && g.cut(i - 2..i) == "->";
        let on_local = ((i > 0 && b[i - 1] == b'.') || arrow) && {
            let before = g.cut(..i - if arrow { 2 } else { 1 });
            let r = before.trim_end_matches(is_word);
            !(arrow && r.ends_with('$')) && bound.contains(before.cut(r.len()..))
        };
        let in_chain = (arrow && on_local) || chained;
        chain_end = in_chain.then_some(i + len);
        let on_local = on_local || chained;
        if w.len() > 2
            && !w.starts_with(|c: char| c.is_ascii_digit())
            && !GUARD_STOP_WORDS.contains(&w)
            && !bound.contains(w)
            && !path
            && !on_local
        {
            out.push(w.to_string());
        }
        i += len;
    }
    out
}

/// Whether a line parses a string into `ty`: `parse::<ty>`, `parse::<path::ty>`, or
/// `: ty = ….parse()`.
fn names_parse_of(row: &str, ty: &str) -> bool {
    let word_end = |s: &str| !s.starts_with(|c: char| c.is_alphanumeric() || c == '_');
    let turbofish = row.match_indices("parse::<").any(|(i, m)| {
        let rest = row.cut(i + m.len()..);
        let end = rest.find(['>', ',']).unwrap_or(rest.len());
        let arg = rest.cut(..end).trim();
        arg.rsplit("::").next() == Some(ty)
    });
    let annotated = row.contains(".parse()")
        && row
            .match_indices(&format!(": {ty}"))
            .any(|(i, m)| word_end(row.cut(i + m.len()..)));
    turbofish || annotated
}

pub(crate) fn snake_case(camel: &str) -> String {
    let mut out = String::new();
    for (i, c) in camel.chars().enumerate() {
        if c.is_uppercase() && i > 0 {
            out.push('_');
        }
        out.extend(c.to_lowercase());
    }
    out
}

/// A function with no sure use is followed through its possible lines (a receiver with
/// no written type) when there are this many or fewer; more means a common name.
const WALK_POSSIBLE_FOLLOW: usize = 24;
/// Most `possible` rows (uses the binder could not place) a walk lists.
const WALK_POSSIBLE_ROWS: usize = 40;

/// One call of a function on the walk.
#[derive(Clone)]
struct WalkEdge {
    caller: String,
    caller_line: usize,
    caller_test: bool,
    path: String,
    line: usize,
    /// A call through an interface or base type the target's type satisfies.
    dispatch: bool,
}

/// `find_references` with `at` and `tests`: from the function at `at`, walk its
/// callers (`bind::bind` at each level) up to the test functions that reach it.
///
/// - Each function on the walk carries the call that put it there and the condition
///   that call runs under (`guard`, `bind::guards`): a static walk says which tests
///   MAY run the function; the guard says what a test must set for it to run.
/// - Trait hop: a method of `impl Trait for Type` with no direct use (it is called
///   through the trait) goes on from every function that names `Type`
///   (AGENT_EDGE_RESEARCH.md "Tests design": reach recall 0.615 → 0.740 offline).
/// - Hubs: past [`HUB_USES`] uses, only the uses inside tests are taken.
pub(crate) fn walk_tests(
    root: &Path,
    at: &str,
    pattern: &str,
    engine: &QueryEngine,
    base: &QueryFilter,
    include_strings: bool,
) -> Result<Value> {
    use std::collections::{BTreeMap, HashMap, HashSet};
    // The walk binds the same files function after function: parse each once.
    let _trees = crate::bind::trees::keep_for_walk();
    let (at_path, at_line) = crate::bind::parse_at(at)?;
    let Some((spec, support)) = crate::bind::spec_for(root, &at_path)
        .and_then(|s| Some((s, crate::parity::walk(s.language())?)))
    else {
        anyhow::bail!(
            "at: the tests walk runs on {} definitions only for now ({at_path})",
            crate::parity::names(|r| r.walk().is_some())
        );
    };
    // The code lines that name `name`; with `strings`, the lines that name it only in a
    // string too.
    let lines_of = |name: &str, strings: bool| -> Result<Vec<(String, usize)>> {
        let filter = QueryFilter {
            language: Some(spec.language()),
            use_contains: false,
            ignore_case: false,
            limit: None,
            offset: None,
            force: true,
            ..base.clone()
        };
        let r = engine.search_with_metadata(name, filter)?;
        Ok(code_rows(
            root,
            &r,
            name,
            strings || include_strings || support.string_uses.is_yes(),
            false,
        )
        .iter()
        .filter_map(|r| {
            Some((
                r["path"].as_str()?.to_string(),
                r["line"].as_u64()? as usize,
            ))
        })
        .collect())
    };
    let rows_of = |name: &str| lines_of(name, false);
    let type_defs = |t: &str| type_defs_in(engine, spec, t);
    let target = at.to_string();
    let mut seen: HashSet<String> = HashSet::from([format!("{at_path}:{at_line}")]);
    let mut seen_tests: HashSet<String> = HashSet::new();
    // The callers of each hopped type, kept for its other trait methods: each method is
    // a path (ripgrep's `matched` and `context` both call `replace`; a second hop
    // skipped gave `matched` no callers, and the setting check judged `context`'s guard
    // alone: held-out check, 2026-11-22).
    let mut hopped: HashMap<String, Vec<WalkEdge>> = HashMap::new();
    let mut frontier = vec![(pattern.to_string(), at.to_string())];
    let mut definition = Value::Null;
    let mut functions = Vec::new();
    let mut tests: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    let mut hubs = Vec::new();
    let mut possible = Vec::new();
    let mut possible_count = 0usize;
    let mut warnings: Vec<String> = Vec::new();
    let mut stopped: Option<&str> = None;
    // The names from each function on the walk down to the target. An agent shown only
    // `sync_all` cannot see that it reaches `async_trace_leaf`, and drops the test
    // (sonnet55-tests-walk, 2026-11-16).
    let mut chain_of: HashMap<String, Vec<String>> =
        HashMap::from([(at.to_string(), vec![pattern.to_string()])]);
    let mut chains: BTreeMap<String, Vec<String>> = BTreeMap::new();
    // The guards on each chain, from the function at the top down to the target, as
    // `(depth, "FN LINE: GUARD")`. ripgrep's `cross` is reached from 100 tests through
    // `RegexMatcher::new`, and only the 3rd call up says they need a line terminator.
    let mut guards_of: HashMap<String, Vec<(usize, String)>> = HashMap::new();
    let mut chain_guards: BTreeMap<String, Vec<(usize, String)>> = BTreeMap::new();
    // The condition around each call, without its early exits: those read internal
    // state (`self.sink.match_count`), and as `likely` words took ripgrep's
    // `quit_byte` from 9 to 86 tests (offline, 2026-11-18).
    let mut cond_of: HashMap<String, String> = HashMap::new();
    // Every call on the walk, also into a function seen before (`unset` needs each path):
    // caller loc → (callee loc, the guard parts of the call).
    let mut calls_of: HashMap<String, Vec<WalkCall>> = HashMap::new();
    // Each function on the walk: (name, path, line).
    let mut fn_at: HashMap<String, (String, String, usize)> = HashMap::new();
    // Each test → every function on the walk it calls.
    let mut test_calls: BTreeMap<(String, usize), Vec<String>> = BTreeMap::new();
    // What a call through an interface or base type needs a test to name
    // (`Spec::dispatch_needs`): callee loc → its group, and the groups (words, why).
    let mut needs_of: HashMap<String, Option<usize>> = HashMap::new();
    let mut need_groups: Vec<(Vec<String>, String)> = Vec::new();
    // Each (test, callee) call → the group each of its lines needs (None: nothing).
    let mut test_needs: HashMap<(String, usize, String), Vec<Option<usize>>> = HashMap::new();
    // Functions with callers the walk did not follow (past the depth or the function
    // limit): any test can reach them, so `unset_tests` starts every test there too.
    // delta's `ansi_term_color_equality_key` lost 3 key tests to `map_styles`: only
    // its `parse_styles_map` path reached a test; the `parse_style_sections` path,
    // which needs no setting, was cut at depth (set 3, 2026-11-23).
    let mut cut: HashSet<String> = HashSet::new();
    // Forwarders taken at the level of their callee (`free_hops`).
    let mut free_hops = 0usize;
    // Functions on a chain with a possible hop: their forwarders cost a level. In
    // ripgrep, untyped `new` calls reach `Walk::new`, and free hops over
    // `build` → `build_many` took `add_child_path` from 41 to 153 tests (2026-11-21).
    let mut doubtful: HashSet<String> = HashSet::new();
    // Past `Spec::walk_depth`, [`WALK_SHADOW_DEPTH`] more levels record calls, guards and
    // the calls of tests, for `unset_tests`, and list nothing. Without them a test seen
    // on only some of its paths is judged on those: delta's `test_word_diff` calls
    // `with_input` (depth 8) and `with_args`; only the `with_args` path, which needs
    // `map_styles`, was seen. They list no new tests: listing them took ripgrep's
    // `matched_dir_entry` from 20 to 41 tests, most wrong (2026-11-22). One level was
    // not enough for `ansi_term_color_equality_key`, one call further down (set 3,
    // 2026-11-23). A function still cut after them goes to `cut`.
    let mut shadow_seen = 0usize;
    let walk_depth = spec.walk_depth();
    for depth in 0..=walk_depth + WALK_SHADOW_DEPTH {
        let last = depth >= walk_depth;
        let end = depth == walk_depth + WALK_SHADOW_DEPTH;
        let mut next = Vec::new();
        let mut level = std::mem::take(&mut frontier);
        while let Some((name, at)) = level.pop() {
            // A C++ destructor `~K` runs where a `K` is built: its lines are those of `K`.
            let mut lines = rows_of(name.strip_prefix('~').unwrap_or(&name))?;
            let implicit = spec.implicit_words(&name);
            for w in implicit {
                lines.extend(rows_of(w)?);
            }
            if !implicit.is_empty() {
                lines.sort();
                lines.dedup();
            }
            let binding = match crate::bind::bind(root, &at, &name, &lines, &type_defs) {
                Ok(b) => b,
                Err(e) if depth > 0 => {
                    if depth <= walk_depth {
                        warnings.push(format!("{name} at {at}: {e}"));
                    }
                    continue;
                }
                Err(e) => return Err(e),
            };
            // The target only: forwarders taken at its level (`free_hops`) are bound
            // here too, and named `replace` as the definition of `leaf`.
            if at == target {
                definition = definition_of(&binding.target, pattern);
            }
            let mut named = name.clone();
            let mut via: Option<String> = None;
            let mut edges: Vec<WalkEdge> = Vec::new();
            let mut maybe: Vec<WalkEdge> = Vec::new();
            for l in &binding.lines {
                if l.import {
                    continue;
                }
                match l.verdict {
                    // Stored in a field or a map: whoever calls that value runs it, not
                    // the callers of this function. fzf's `BuildPattern` stores
                    // `algo.EqualMatch`, and every test that built a pattern was listed
                    // for `ToRunes` (live round 2, 2026-11-24).
                    crate::bind::Verdict::This if l.stored => {}
                    // Setup code (a `describe` body, a `beforeEach` hook) runs for each
                    // test it serves: hono's `app.use('/posts/*', methodOverride(…))`
                    // sits in a `describe`, and its tests send the requests.
                    crate::bind::Verdict::This if l.caller.is_none() => {
                        for (c, cl) in spec.setup_tests(root, &name, &l.path, l.line) {
                            edges.push(WalkEdge {
                                caller: c,
                                caller_line: cl,
                                caller_test: true,
                                path: l.path.clone(),
                                line: l.line,
                                dispatch: false,
                            });
                        }
                    }
                    // A `Possible` line with `dispatch` calls through an interface or base
                    // type the target's type satisfies, and runs it: gin's tests reach
                    // `Engine.ServeHTTP` only through `PerformRequest(r http.Handler, …)`
                    // (2026-11-24).
                    crate::bind::Verdict::This | crate::bind::Verdict::Possible
                        if l.verdict == crate::bind::Verdict::This || l.dispatch =>
                    {
                        let Some((c, cl)) = l.caller.as_ref().zip(l.caller_line) else {
                            continue;
                        };
                        // A per-test hook (JUnit `@BeforeEach`) runs for each test of its
                        // class; the runner calls it, so it has no callers of its own.
                        if let Some(tests) = spec.hook_tests(root, &l.path, cl) {
                            for (t, tl) in tests {
                                edges.push(WalkEdge {
                                    caller: t,
                                    caller_line: tl,
                                    caller_test: true,
                                    path: l.path.clone(),
                                    line: l.line,
                                    dispatch: l.verdict == crate::bind::Verdict::Possible
                                        || l.dispatch,
                                });
                            }
                            continue;
                        }
                        edges.push(WalkEdge {
                            caller: c.clone(),
                            caller_line: cl,
                            caller_test: l.caller_test,
                            path: l.path.clone(),
                            line: l.line,
                            // A `This` line with `dispatch` runs the target only for some
                            // runtime classes (Ruby: a call through a base class).
                            dispatch: l.verdict == crate::bind::Verdict::Possible || l.dispatch,
                        });
                    }
                    crate::bind::Verdict::Possible => {
                        if let (Some(c), Some(cl)) = (&l.caller, l.caller_line) {
                            maybe.push(WalkEdge {
                                caller: c.clone(),
                                caller_line: cl,
                                caller_test: l.caller_test,
                                path: l.path.clone(),
                                line: l.line,
                                dispatch: false,
                            });
                        }
                        if depth > walk_depth {
                            continue;
                        }
                        possible_count += 1;
                        if possible.len() < WALK_POSSIBLE_ROWS {
                            let mut row = json!({"path": l.path, "line": l.line, "calls": name});
                            if let Some(c) = &l.caller {
                                row["in"] = json!(c);
                            }
                            possible.push(row);
                        }
                    }
                    crate::bind::Verdict::Other => {}
                    // Taken by the arm with `dispatch` above.
                    crate::bind::Verdict::This => {}
                }
            }
            let t = &binding.target;
            // `str::parse` runs `FromStr::from_str` and never names it: a line that
            // names the type next to `parse` calls it (`s.parse::<T>()`,
            // `let x: T = s.parse()`). ripgrep's `append_char` lost 2 of its 6 tests to
            // `definition.parse::<HyperlinkFormat>()` (live round 5, 2026-11-17).
            if name == "from_str"
                && t.trait_impl
                    .as_deref()
                    .and_then(|tr| tr.rsplit("::").next())
                    == Some("FromStr")
                && let Some(ty) = &t.impl_type
            {
                let parse_lines: Vec<(String, usize)> = rows_of(ty)?
                    .into_iter()
                    .filter(|(p, l)| {
                        std::fs::read_to_string(root.join(p))
                            .ok()
                            .and_then(|s| s.lines().nth(l - 1).map(str::to_string))
                            .is_some_and(|row| names_parse_of(&row, ty))
                    })
                    .collect();
                for ((p, l), f) in
                    parse_lines
                        .iter()
                        .zip(crate::bind::enclosing_fns(root, ty, &parse_lines))
                {
                    if let (Some(c), Some(cl), None) = (f.caller, f.caller_line, f.defines) {
                        edges.push(WalkEdge {
                            caller: c,
                            caller_line: cl,
                            caller_test: f.caller_test,
                            path: p.clone(),
                            line: *l,
                            dispatch: false,
                        });
                    }
                }
            }
            // Called only through its trait (a method of `impl Trait for Type` with no
            // direct use): go on from the functions that name the type. Before the
            // possible lines: those are the trait's other callers (`sink.matched(…)`).
            // A type hopped before: the same callers, so its functions are not walked
            // again (`seen`), but the calls record this method's path (`calls_of`).
            let mut hopped_again = false;
            if edges.is_empty()
                && let Some(ty) = &t.impl_type
                && (t.trait_impl.is_some() || spec.hops_by_class())
            {
                if let Some(known) = hopped.get(ty) {
                    edges = known.clone();
                    hopped_again = true;
                } else {
                    let tl = rows_of(ty)?;
                    for ((p, l), f) in tl.iter().zip(crate::bind::enclosing_fns(root, ty, &tl)) {
                        if let (Some(c), Some(cl), None) = (f.caller, f.caller_line, f.defines) {
                            edges.push(WalkEdge {
                                caller: c,
                                caller_line: cl,
                                caller_test: f.caller_test,
                                path: p.clone(),
                                line: *l,
                                dispatch: false,
                            });
                        }
                    }
                    hopped.insert(ty.clone(), edges.clone());
                }
                via = Some(match &t.trait_impl {
                    Some(tr) => format!("{name} is in impl {tr} for {ty}"),
                    None => format!("{name} has no typed caller: it runs on a {ty}"),
                });
                named = ty.clone();
            }
            // No sure use: go on from the lines the binder could not place (a receiver
            // with no written type: ripgrep's `config.search_reader(…)` in
            // `SearcherTester::test`). Recall first; a guard and the setter's tests
            // narrow it down.
            // Not for a trait method (its type was hopped already), and not past
            // [`WALK_POSSIBLE_FOLLOW`] lines: ripgrep's `SummarySink::finish` took every
            // `debug_struct(…).finish()` in the tree.
            let mut maybe_hop = false;
            if edges.is_empty()
                && t.trait_impl.is_none()
                && !maybe.is_empty()
                && maybe.len() <= WALK_POSSIBLE_FOLLOW
            {
                edges = std::mem::take(&mut maybe);
                maybe_hop = true;
            }
            // Tests calling it directly are listed, not walked, so they do not count.
            // `Spec::hub_by_callers`: nor do more calls from one function, or calls from a
            // function the walk has seen.
            let hub = if spec.hub_by_callers() {
                edges
                    .iter()
                    .filter(|e| !e.caller_test)
                    .map(|e| format!("{}:{}", e.path, e.caller_line))
                    .filter(|l| !seen.contains(l))
                    .collect::<HashSet<_>>()
                    .len()
                    > HUB_USES
            } else {
                edges.iter().filter(|e| !e.caller_test).count() > HUB_USES
            };
            if hub && !hopped_again && !last {
                hubs.push(json!({
                    "fn": name,
                    "at": at,
                    "uses": edges.len(),
                    "uses_in_tests": edges.iter().filter(|e| e.caller_test).count(),
                }));
            }
            // Past a hub, only helpers in test code (`run_test` calling `block_on`), sure
            // or possible: `create_runtime().block_on(…)` has no written receiver type.
            if hub {
                edges.extend(maybe.into_iter().filter(|e| !e.caller_test));
            }
            let mut down = chain_of
                .get(&at)
                .cloned()
                .unwrap_or_else(|| vec![name.clone()]);
            if named != name {
                down.insert(0, named.clone());
            }
            let guards = spec.guard_parts_outer(
                root,
                &named,
                &edges
                    .iter()
                    .map(|e| (e.path.clone(), e.line))
                    .collect::<Vec<_>>(),
            );
            let test_code = if hub {
                crate::bind::in_test_code(
                    root,
                    &edges
                        .iter()
                        .map(|e| (e.path.clone(), e.line))
                        .collect::<Vec<_>>(),
                )
            } else {
                vec![true; edges.len()]
            };
            for ((e, (g, outer)), helper) in edges.into_iter().zip(guards).zip(test_code) {
                let loc = format!("{}:{}", e.path, e.caller_line);
                let need = if e.dispatch {
                    // Equal words share a group. Past 64 groups (one bit each), a new
                    // need counts as named: the first ones are nearest the target.
                    // CommonMark's `setEnvironment` had 89 groups, 77 distinct, and kept
                    // all 250 tests.
                    *needs_of.entry(at.clone()).or_insert_with(|| {
                        spec.dispatch_needs(root, &at).and_then(|w| {
                            if let Some(g) = need_groups.iter().position(|(x, _)| *x == w) {
                                return Some(g);
                            }
                            if need_groups.len() == 64 {
                                return None;
                            }
                            need_groups.push((
                                w,
                                format!("{at}: calls {named} through an interface or base type"),
                            ));
                            Some(need_groups.len() - 1)
                        })
                    })
                } else {
                    None
                };
                if e.caller_test {
                    test_needs
                        .entry((e.path.clone(), e.caller_line, at.clone()))
                        .or_default()
                        .push(need);
                    let calls = test_calls
                        .entry((e.path.clone(), e.caller_line))
                        .or_default();
                    if !calls.contains(&at) {
                        calls.push(at.clone());
                    }
                    if last {
                        continue;
                    }
                    if seen_tests.insert(loc) {
                        tests.entry(e.path.clone()).or_default().push(json!([
                            e.caller_line,
                            e.caller,
                            named,
                            at
                        ]));
                        if down.len() > 1 {
                            chains.entry(at.clone()).or_insert_with(|| down.clone());
                        }
                        if let Some(g) = guards_of.get(&at).filter(|g| !g.is_empty()) {
                            chain_guards.entry(at.clone()).or_insert_with(|| g.clone());
                        }
                    }
                    continue;
                }
                if !helper {
                    continue;
                }
                // A path with a possible hop is a guess. Past the depth the walk takes
                // only sure calls, and a guess is never cut: as a cut end,
                // `spawn_blocking` (reached through `shutdown` by name) kept 10 more
                // tests on tokio's `fire`, none right; as a path, 8 → 15 tests.
                let doubt = maybe_hop || doubtful.contains(&at);
                if last && doubt {
                    continue;
                }
                if end {
                    if !doubt {
                        cut.insert(at.clone());
                    }
                    continue;
                }
                calls_of.entry(loc.clone()).or_default().push(WalkCall {
                    callee: at.clone(),
                    use_line: e.line,
                    needs: need,
                    // The conditions around the innermost one count too: they are
                    // not shown (the row names the nearest), but a test must pass them.
                    guards: g.0.iter().chain(&g.1).chain(&outer).cloned().collect(),
                });
                fn_at
                    .entry(loc.clone())
                    .or_insert_with(|| (e.caller.clone(), e.path.clone(), e.caller_line));
                if seen.contains(&loc) {
                    continue;
                }
                if last {
                    if shadow_seen >= WALK_SHADOW_FUNCTIONS {
                        if !doubt {
                            cut.insert(loc);
                        }
                        continue;
                    }
                    shadow_seen += 1;
                    seen.insert(loc.clone());
                    if doubt {
                        doubtful.insert(loc.clone());
                    }
                    next.push((e.caller, loc));
                    continue;
                }
                if seen.len() > spec.walk_functions() {
                    stopped = Some("functions");
                    if !doubt {
                        cut.insert(loc.clone());
                    }
                    continue;
                }
                seen.insert(loc.clone());
                let mut row = json!({
                    "fn": e.caller,
                    "path": e.path,
                    "line": e.caller_line,
                    "calls": named,
                    "use_line": e.line,
                    "depth": depth,
                });
                let (cond, exits) = g;
                if let Some((_, c)) = &cond {
                    cond_of.insert(loc.clone(), c.clone());
                }
                let mut on_way = guards_of.get(&at).cloned().unwrap_or_default();
                let mut all = cond.into_iter().chain(exits);
                if let Some((gl, mut gt)) = all.next() {
                    for (l, t) in all {
                        gt.push_str(&format!("; {l}: {t}"));
                    }
                    row["guard"] = json!(format!("{gl}: {gt}"));
                    on_way.insert(0, (depth, format!("{} {gl}: {gt}", e.caller)));
                }
                guards_of.insert(loc.clone(), on_way);
                if let Some(v) = &via {
                    row["via"] = json!(v);
                }
                if maybe_hop {
                    row["possible"] = json!(true);
                }
                functions.push(row);
                let mut up = down.clone();
                up.insert(0, e.caller.clone());
                chain_of.insert(loc.clone(), up);
                // A forwarder (`fn park(&mut self, h: &Handle) { self.inner.park(h) }`)
                // costs no level: tokio's typed path from `smoke` to `instant_to_tick`
                // is 11 calls, 4 of them forwarders (2026-11-21).
                if doubt {
                    doubtful.insert(loc.clone());
                }
                if free_hops < WALK_FREE_HOPS
                    && !doubt
                    && forwards(root, &e.path, e.caller_line, &named)
                {
                    free_hops += 1;
                    level.push((e.caller, loc));
                } else {
                    next.push((e.caller, loc));
                }
            }
        }
        frontier = next;
        if frontier.is_empty() {
            break;
        }
        if depth + 1 == walk_depth {
            stopped = Some("depth");
        }
    }
    for rows in tests.values_mut() {
        rows.sort_by_key(|r| r[0].as_u64());
    }
    // Tests that pass no path's guards: each needs a setting they never set.
    let rows = |w: &str| rows_of(w).unwrap_or_default();
    let text_rows = |w: &str| lines_of(w, true).unwrap_or_default();
    let unset = match spec.settings() {
        Some(rd) => unset_tests(
            root,
            (spec, rd),
            &target,
            &calls_of,
            &fn_at,
            &test_calls,
            &cut,
            (&rows, &text_rows),
        ),
        None => Default::default(),
    };
    let mut unset_out: BTreeMap<(String, String), BTreeMap<String, Vec<usize>>> = BTreeMap::new();
    if !unset.is_empty() {
        for (path, rows) in tests.iter_mut() {
            rows.retain(|r| {
                let line = r[0].as_u64().unwrap_or(0) as usize;
                match unset.get(&(path.clone(), line)) {
                    Some(why) => {
                        unset_out
                            .entry(why.clone())
                            .or_default()
                            .entry(path.clone())
                            .or_default()
                            .push(line);
                        false
                    }
                    None => true,
                }
            });
        }
        tests.retain(|_, rows| !rows.is_empty());
        let kept: HashSet<String> = tests
            .values()
            .flatten()
            .filter_map(|r| r[3].as_str().map(str::to_string))
            .collect();
        chains.retain(|at, _| kept.contains(at));
        chain_guards.retain(|at, _| kept.contains(at));
    }
    // Tests that never name what a call through an interface or base type needs, on
    // every path (`Spec::dispatch_needs`): the runtime types that inherit the callee
    // and the functions that create them. YamlDotNet's
    // `ObjectFactoryBase.ExecuteOnDeserialized` runs only for a `LambdaObjectFactory`;
    // every deserializing test reached it through `IObjectFactory` (2 of 220 right,
    // tune, 2026-11-27).
    let mut dispatch_left = 0usize;
    if !need_groups.is_empty() && need_groups.len() <= 64 {
        let left = dispatch_left_out(
            root,
            &target,
            &calls_of,
            &fn_at,
            &tests,
            &test_calls,
            &test_needs,
            &cut,
            &need_groups,
        );
        if !left.is_empty() {
            for (path, rows) in tests.iter_mut() {
                rows.retain(|r| {
                    let line = r[0].as_u64().unwrap_or(0) as usize;
                    match left.get(&(path.clone(), line)) {
                        Some(&g) => {
                            let (w, why) = &need_groups[g];
                            unset_out
                                .entry((w.join(" or "), why.clone()))
                                .or_default()
                                .entry(path.clone())
                                .or_default()
                                .push(line);
                            dispatch_left += 1;
                            false
                        }
                        None => true,
                    }
                });
            }
            tests.retain(|_, rows| !rows.is_empty());
            let kept: HashSet<String> = tests
                .values()
                .flatten()
                .filter_map(|r| r[3].as_str().map(str::to_string))
                .collect();
            chains.retain(|at, _| kept.contains(at));
            chain_guards.retain(|at, _| kept.contains(at));
        }
    }
    let test_count: usize = tests.values().map(Vec::len).sum();
    // Past [`WALK_LIKELY_MIN`] tests, mark the ones whose body names the target, its
    // type, or a word of a guard next to it: those set up what the guard reads. Offline
    // (16 questions, 2026-11-16) F1 0.655 → 0.82; below the limit the walk is already
    // close and marking cut recall (`set_thread_id` 18 → 9).
    // (the words, the marked tests by file)
    type Likely = (Vec<String>, BTreeMap<String, Vec<u64>>);
    let mut likely: Option<Likely> = None;
    if test_count > WALK_LIKELY_MIN {
        let mut words: Vec<String> = vec![pattern.to_string()];
        if let Some(t) = definition["impl"].as_str() {
            words.extend(spec.type_words(root, definition["path"].as_str().unwrap_or_default(), t));
        }
        let stop = spec.guard_stop_words();
        // Depth 0 only: depth 1 too was tried (recall 0.861, F1 0.659).
        for f in &functions {
            if f["depth"] != json!(0) {
                continue;
            }
            let loc = format!("{}:{}", f["path"].as_str().unwrap_or_default(), f["line"]);
            let Some(g) = cond_of.get(&loc) else {
                continue;
            };
            let bound = match (f["path"].as_str(), f["line"].as_u64()) {
                (Some(p), Some(l)) => spec.bound_names(root, p, l as usize),
                _ => Default::default(),
            };
            let gw: Vec<String> = guard_words(g, &bound)
                .into_iter()
                .filter(|w| !stop.contains(&w.as_str()))
                .collect();
            if let (Some(p), Some(l)) = (f["path"].as_str(), f["line"].as_u64()) {
                words.extend(spec.guard_owner_words(root, p, l as usize, g, &gw));
            }
            words.extend(gw);
        }
        words.sort();
        words.dedup();
        let lines: Vec<(String, usize)> = tests
            .iter()
            .flat_map(|(p, rows)| {
                rows.iter()
                    .filter_map(|r| Some((p.clone(), r[0].as_u64()? as usize)))
            })
            .collect();
        let mut marked: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for ((p, l), m) in lines
            .iter()
            .zip(crate::bind::bodies_name(root, &lines, &words))
        {
            if m {
                marked.entry(p.clone()).or_default().push(*l as u64);
            }
        }
        // A mark on every test says nothing, and read as "all checked": with the setter
        // check, `sink_slow_multi_line` showed "likely: 26 of the 26", and Sonnet
        // returned the 26 unchecked (live round 8, 2026-11-19; key 11).
        let n: usize = marked.values().map(Vec::len).sum();
        if n > 0 && n < test_count {
            likely = Some((words, marked));
        }
    }
    let mut out = json!({
        "definition": definition,
        "tests": tests,
        "test_count": test_count,
        "chains": chains,
        "functions": functions,
        "hubs": hubs,
        "possible": possible,
        "possible_count": possible_count,
        "has_more": false,
    });
    if let Some((words, marked)) = likely {
        out["likely_count"] = json!(marked.values().map(Vec::len).sum::<usize>());
        out["likely"] = json!(marked);
        out["likely_words"] = json!(words);
    }
    // The rule the text output ends with. Haiku read only `--json` in 2 of 3 tokio
    // sessions, never saw it, and returned every test the walk listed (live round 6,
    // 2026-11-18: `globals` 52 tests for a key of 4).
    if test_count > 0 {
        out["note"] = json!(WALK_NOTE);
    }
    if test_count > WALK_LIKELY_MIN {
        out["check"] = json!(WALK_CHECK);
    }
    if !chain_guards.is_empty() {
        // `{calls_at: [[depth, "FN LINE: GUARD"], ...]}`, the top of the chain first.
        out["chain_guards"] = json!(chain_guards);
    }
    if !unset_out.is_empty() {
        let mut rows: Vec<Value> = unset_out
            .into_iter()
            .map(|((w, g), t)| {
                let n: usize = t.values().map(Vec::len).sum();
                json!({"needs": w, "guard": g, "count": n, "tests": t})
            })
            .collect();
        rows.sort_by_key(|r| std::cmp::Reverse(r["count"].as_u64()));
        out["unset_count"] = json!(unset.len() + dispatch_left);
        out["unset"] = json!(rows);
    }
    if let Some(s) = stopped {
        out["stopped"] = json!(s);
    }
    if !warnings.is_empty() {
        out["walk_warnings"] = json!(warnings);
    }
    Ok(out)
}

/// The tests of a walk with no path to `target` that names, at or above each call
/// through an interface or base type, one word of what that call needs (`groups`):
/// test → the group that stopped it. A function the walk cut (`cut`: callers not
/// followed) may be reached from any test, as in [`unset_tests`].
#[allow(clippy::too_many_arguments)]
fn dispatch_left_out(
    root: &Path,
    target: &str,
    calls_of: &std::collections::HashMap<String, Vec<WalkCall>>,
    fn_at: &std::collections::HashMap<String, (String, String, usize)>,
    tests: &std::collections::BTreeMap<String, Vec<Value>>,
    test_calls: &std::collections::BTreeMap<(String, usize), Vec<String>>,
    test_needs: &std::collections::HashMap<(String, usize, String), Vec<Option<usize>>>,
    cut: &std::collections::HashSet<String>,
    groups: &[(Vec<String>, String)],
) -> std::collections::HashMap<(String, usize), usize> {
    let mut fns: Vec<(&String, (String, usize))> = fn_at
        .iter()
        .map(|(loc, (_, p, l))| (loc, (p.clone(), *l)))
        .collect();
    fns.sort();
    let test_list: Vec<(String, usize)> = tests
        .iter()
        .flat_map(|(p, rows)| {
            rows.iter()
                .filter_map(|r| Some((p.clone(), r[0].as_u64()? as usize)))
        })
        .collect();
    let lines: Vec<(String, usize)> = fns
        .iter()
        .map(|(_, x)| x.clone())
        .chain(test_list.iter().cloned())
        .collect();
    let words: Vec<Vec<String>> = groups.iter().map(|(w, _)| w.clone()).collect();
    let masks = crate::bind::bodies_name_groups(root, &lines, &words);
    let setup = crate::bind::setup_groups(root, &test_list, &words);
    let fn_mask: std::collections::HashMap<&str, u64> = fns
        .iter()
        .zip(&masks)
        .map(|((loc, _), m)| (loc.as_str(), *m))
        .collect();
    let test_mask: std::collections::HashMap<&(String, usize), u64> = test_list
        .iter()
        .zip(&masks[fns.len()..])
        .zip(&setup)
        .map(|((t, m), s)| (t, m | s))
        .collect();
    let mut memo: NeedsMemo = std::collections::HashMap::new();
    let mut out = std::collections::HashMap::new();
    // Sorted: `needs_reach` marks a function on a cycle as reaching nothing while it is
    // explored, and the memo keeps that, so the order of the starts reaches the answer.
    let mut cut: Vec<&String> = cut.iter().collect();
    cut.sort();
    for t in &test_list {
        let mask = test_mask.get(t).copied().unwrap_or(0);
        let mut blocked = 0u64;
        let mut ok = false;
        for at in test_calls.get(t).map(Vec::as_slice).unwrap_or_default() {
            let needs = test_needs
                .get(&(t.0.clone(), t.1, at.clone()))
                .map(Vec::as_slice)
                .unwrap_or(&[None]);
            if !needs.iter().any(|n| n.is_none_or(|g| mask & (1 << g) != 0)) {
                for g in needs.iter().flatten() {
                    blocked |= 1 << g;
                }
                continue;
            }
            let m = mask | fn_mask.get(at.as_str()).copied().unwrap_or(0);
            let (r, b) = needs_reach(at, m, target, calls_of, &fn_mask, &mut memo);
            blocked |= b;
            if r {
                ok = true;
                break;
            }
        }
        if !ok {
            // A cut function may have unseen callers in this test.
            ok = cut.iter().copied().any(|c| {
                let m = mask | fn_mask.get(c.as_str()).copied().unwrap_or(0);
                needs_reach(c, m, target, calls_of, &fn_mask, &mut memo).0
            });
        }
        if !ok && blocked != 0 {
            out.insert(t.clone(), blocked.trailing_zeros() as usize);
        }
    }
    out
}

/// (function loc, the groups named so far) → (it reaches the target, the groups that
/// stopped a call on the way).
type NeedsMemo = std::collections::HashMap<(String, u64), (bool, u64)>;

/// Whether `loc`, with the groups `mask` named at or above it, reaches `target` through
/// calls whose needs are named ([`dispatch_left_out`]).
fn needs_reach(
    loc: &str,
    mask: u64,
    target: &str,
    calls_of: &std::collections::HashMap<String, Vec<WalkCall>>,
    fn_mask: &std::collections::HashMap<&str, u64>,
    memo: &mut NeedsMemo,
) -> (bool, u64) {
    if loc == target {
        return (true, 0);
    }
    let key = (loc.to_string(), mask);
    if let Some(&r) = memo.get(&key) {
        return r;
    }
    // A cycle reaches nothing new.
    memo.insert(key.clone(), (false, 0));
    let mut blocked = 0u64;
    for c in calls_of.get(loc).map(Vec::as_slice).unwrap_or_default() {
        if let Some(g) = c.needs
            && mask & (1 << g) == 0
        {
            blocked |= 1 << g;
            continue;
        }
        let m = mask | fn_mask.get(c.callee.as_str()).copied().unwrap_or(0);
        let (ok, b) = needs_reach(&c.callee, m, target, calls_of, fn_mask, memo);
        blocked |= b;
        if ok {
            memo.insert(key, (true, 0));
            return (true, 0);
        }
    }
    memo.insert(key, (false, blocked));
    (false, blocked)
}

/// One call on the walk, from the function it is in.
struct WalkCall {
    callee: String,
    use_line: usize,
    /// The `need_groups` entry a test must name for this call to run the callee.
    needs: Option<usize>,
    guards: Vec<crate::bind::Guard>,
}

/// Why a test cannot run the target: (the setting it never sets, "FN LINE: GUARD").
type Unset = (String, String);

/// The tests of a walk that pass no path's guards: on every path to the target, a call
/// needs a setting on (`Settings::set_words`) that neither the test nor a function
/// above that call sets (`Settings::bodies_set`). A name is a setting only when a test
/// of the walk, or a function on it other than the guard's own, sets it:
/// `binary_byte_offset` is state `detect_binary` keeps, not a setting. Nor is a name
/// that can be on with no test setting it (`Settings::on_unset`).
///
/// The graph is the same in every language; `rd` reads the text (the language's
/// guards, assignments, calls and parameters).
///
/// - A guard on a parameter (`if enabled`) needs what the callers on the walk pass:
///   `create_io_stack(cfg.enable_io, …)` needs `enable_io`; a literal `true`, or an
///   argument that is not a field, needs nothing. A parameter passed on is followed
///   up to [`PARAM_DEPTH`] callers.
/// - A function that sets a word (`self.enable_io = true`), or calls one that does
///   (`enable_all`), is its setter: a call of it sets the word (`rows` finds the lines).
#[allow(clippy::too_many_arguments)]
fn unset_tests(
    root: &Path,
    (spec, rd): (&dyn crate::bind::Spec, &dyn Settings),
    target: &str,
    calls_of: &std::collections::HashMap<String, Vec<WalkCall>>,
    fn_at: &std::collections::HashMap<String, (String, String, usize)>,
    test_calls: &std::collections::BTreeMap<(String, usize), Vec<String>>,
    cut: &std::collections::HashSet<String>,
    (rows, text_rows): (Rows, Rows),
) -> std::collections::HashMap<(String, usize), Unset> {
    use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
    let stop = spec.guard_stop_words();
    let usable = |x: &str| x.len() > 2 && !GUARD_STOP_WORDS.contains(&x) && !stop.contains(&x);
    // Who calls each function on the walk: callee → [(caller, call)].
    // Callers by name: the lists below, and the guards read from them, do not
    // follow HashMap order.
    let mut by_caller: Vec<(&String, &Vec<WalkCall>)> = calls_of.iter().collect();
    by_caller.sort_by_key(|(caller, _)| *caller);
    let mut callers: HashMap<&str, Vec<(&str, &WalkCall)>> = HashMap::new();
    for &(caller, calls) in &by_caller {
        for call in calls {
            callers
                .entry(call.callee.as_str())
                .or_default()
                .push((caller.as_str(), call));
        }
    }
    // The fields the callers of `f` pass as its parameter `i`; None when one passes
    // something else (`true`, a local, a computation).
    #[allow(clippy::too_many_arguments)]
    fn passed(
        root: &Path,
        rd: &dyn Settings,
        (name, path, line): (&str, &str, usize),
        i: usize,
        depth: usize,
        callers: &HashMap<&str, Vec<(&str, &WalkCall)>>,
        fn_at: &HashMap<String, (String, String, usize)>,
        rows: &dyn Fn(&str) -> Vec<(String, usize)>,
    ) -> Option<Vec<String>> {
        let (has_self, ps) = rd.fn_params(root, path, line)?;
        let param = ps.get(i)?.clone();
        // Its calls: (caller, its path, its line, the call's line). On the walk, its
        // callers there; else every line that calls it by name (`create_io_stack` is
        // off the walk when the arm it builds the variant for is on it).
        let key = format!("{path}:{line}");
        let sites: Vec<(String, String, usize, usize)> = match callers.get(key.as_str()) {
            Some(cs) => cs
                .iter()
                .map(|(c, call)| {
                    let (n, p, l) = fn_at.get(*c)?;
                    Some((n.clone(), p.clone(), *l, call.use_line))
                })
                .collect::<Option<_>>()?,
            None => {
                let lines: Vec<(String, usize)> = rows(name)
                    .into_iter()
                    .filter(|(p, l)| {
                        std::fs::read_to_string(root.join(p))
                            .ok()
                            .and_then(|s| s.lines().nth(l - 1).map(|t| rd.calls_fn(t, name)))
                            .unwrap_or(false)
                    })
                    .collect();
                if lines.is_empty() || lines.len() > PARAM_SITES {
                    return None;
                }
                let fns = crate::bind::enclosing_fns(root, name, &lines);
                lines
                    .iter()
                    .zip(fns)
                    .map(|((p, l), lf)| Some((lf.caller?, p.clone(), lf.caller_line?, *l)))
                    .collect::<Option<_>>()?
            }
        };
        let mut out = Vec::new();
        for (cname, cpath, cline, use_line) in &sites {
            let arg = rd.call_arg(root, cpath, *use_line, name, (i, &param), has_self)?;
            let (x, alone) = rd.passed_name(&arg)?;
            if !alone {
                out.push(x);
                continue;
            }
            // A parameter of the caller, passed on.
            let (_, ps) = rd.fn_params(root, cpath, *cline)?;
            let j = ps.iter().position(|p| *p == x)?;
            if depth + 1 >= PARAM_DEPTH {
                return None;
            }
            out.extend(passed(
                root,
                rd,
                (cname, cpath, *cline),
                j,
                depth + 1,
                callers,
                fn_at,
                rows,
            )?);
        }
        out.sort();
        out.dedup();
        (!out.is_empty()).then_some(out)
    }
    // The parameters of each function: (takes self, names).
    let mut params_of: HashMap<String, Option<(bool, Vec<String>)>> = HashMap::new();
    // When `w` is a parameter of the function at `f`: Some(the fields its callers pass),
    // or Some(None) when one passes something else.
    let param_need = |(name, path, line): (&str, &str, usize),
                      w: &str,
                      params_of: &mut HashMap<String, Option<(bool, Vec<String>)>>|
     -> Option<Option<Vec<String>>> {
        let ps = params_of
            .entry(format!("{path}:{line}"))
            .or_insert_with(|| rd.fn_params(root, path, line));
        let i = ps.as_ref()?.1.iter().position(|p| p == w)?;
        Some(
            passed(root, rd, (name, path, line), i, 0, &callers, fn_at, rows)
                .map(|a| a.into_iter().filter(|x| usable(x)).collect::<Vec<_>>())
                .filter(|a| !a.is_empty()),
        )
    };
    // What a variant's constructions need: each runs under a condition with a setting
    // (`if enabled { IoStack::Enabled(..) }`). A construction with no such condition
    // (`new_multi_thread` builds `Kind::MultiThread`) needs nothing, so neither does
    // the arm: the functions that call it can be many levels above the test.
    // A variant built only in match arms (`bits if bits == BOX | UL => BoxWithUnderline`)
    // is set by the string the code spells it with on one line, outside the tests:
    // `BoxWithUnderline(style) => (style, "box ul")`. A test needs that string; it is no
    // need when it is also a default (`default_value = "box"`): delta, 2026-11-22.
    let variant_strings = |var: &str| -> Option<Vec<String>> {
        let text = |p: &str, l: usize| {
            std::fs::read_to_string(root.join(p))
                .ok()
                .and_then(|s| s.lines().nth(l.wrapping_sub(1)).map(str::to_string))
                .unwrap_or_default()
        };
        let lines = rows(var);
        let fns = crate::bind::enclosing_fns(root, var, &lines);
        let mut out = Vec::new();
        for ((p, l), lf) in lines.iter().zip(fns) {
            let t = text(p, *l);
            if lf.caller_test || !t.contains("=>") || !crate::bind::names_word(&t, var) {
                continue;
            }
            let lits: Vec<&str> = t.split('"').skip(1).step_by(2).collect();
            let [lit] = lits[..] else { continue };
            if lit.len() >= 3
                && lit
                    .bytes()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b" -_".contains(&c))
            {
                out.push(format!("\"{lit}\""));
            }
        }
        out.sort();
        out.dedup();
        let defaults = rows("default_value");
        let default = |q: &str| defaults.iter().any(|(p, l)| text(p, *l).contains(q));
        (!out.is_empty() && !out.iter().any(|q| default(q))).then_some(out)
    };
    let variant_need = |v: &str,
                        params_of: &mut HashMap<String, Option<(bool, Vec<String>)>>|
     -> Option<Vec<String>> {
        let var = v.rsplit("::").next()?;
        let lines: Vec<(String, usize)> = rows(var)
            .into_iter()
            .filter(|(p, l)| {
                let t = std::fs::read_to_string(root.join(p))
                    .ok()
                    .and_then(|s| s.lines().nth(l - 1).map(str::to_string))
                    .unwrap_or_default();
                t.contains(v)
                    && !t.contains("=>")
                    && !t.contains("let ")
                    && !t.contains("matches!")
                    && !t.trim_start().starts_with('|')
            })
            .collect();
        if lines.is_empty() {
            return variant_strings(var);
        }
        if lines.len() > VARIANT_BUILDS {
            return None;
        }
        let parts: Vec<crate::bind::GuardParts> = spec
            .guard_parts_outer(root, var, &lines)
            .into_iter()
            .map(|(g, _)| g)
            .collect();
        let fns = crate::bind::enclosing_fns(root, var, &lines);
        let mut out = Vec::new();
        for (((p, _), (cond, _)), lf) in lines.iter().zip(parts).zip(fns) {
            let (Some(fl), Some(fname), false) = (lf.caller_line, lf.caller, lf.caller_test) else {
                return None;
            };
            let (_, gt) = cond?;
            let mut got = false;
            for (w, alone, computed) in rd.set_words(&gt) {
                if alone {
                    out.extend(param_need((&fname, p, fl), &w, params_of)??);
                    got = true;
                } else if !computed && usable(&w) {
                    out.push(w);
                    got = true;
                }
            }
            if !got {
                return None;
            }
        }
        out.sort();
        out.dedup();
        Some(out)
    };
    let mut variants: HashMap<String, Option<Vec<String>>> = HashMap::new();
    // The files of the walk: setters and fillers in other files are not followed. In
    // path order: `local_need` takes the first file that reads a method's variants.
    let files: BTreeSet<&str> = fn_at
        .values()
        .map(|(_, p, _)| p.as_str())
        .chain(test_calls.keys().map(|(p, _)| p.as_str()))
        .collect();
    let mut filled: HashMap<String, Option<Vec<Vec<String>>>> = HashMap::new();
    let mut locals: HashMap<String, Option<Vec<Vec<String>>>> = HashMap::new();
    // The words each call needs: (caller, call, [(any of these words, "FN LINE: GUARD")]).
    let mut words: BTreeSet<String> = BTreeSet::new();
    type Want<'a> = (&'a str, &'a WalkCall, Vec<(Vec<String>, String)>);
    let mut wants: Vec<Want> = Vec::new();
    for &(caller, calls) in &by_caller {
        let Some((name, path, line)) = fn_at.get(caller) else {
            continue;
        };
        let mut bound: Option<HashSet<String>> = None;
        for call in calls {
            let mut need = Vec::new();
            for (gl, gt) in &call.guards {
                for (w, alone, computed) in rd.set_words(gt) {
                    if !usable(&w) {
                        continue;
                    }
                    let label = format!("{name} {gl}: {gt}");
                    // A collection that must not be empty: what its fillers run under.
                    if !alone && rd.needs_filled(gt, &w) {
                        let clauses = filled
                            .entry(w.clone())
                            .or_insert_with(|| rd.fill_need(root, &w, rows, &files))
                            .clone();
                        // A clause with a word that is no setting is left out: dropping
                        // the word would make the clause harder to pass.
                        for c in clauses.into_iter().flatten() {
                            if c.iter().all(|x| usable(x)) {
                                words.extend(c.iter().cloned());
                                need.push((c, label.clone()));
                            }
                        }
                        continue;
                    }
                    // A parameter (`if enabled`): what the callers pass.
                    if alone && let Some(r) = param_need((name, path, *line), &w, &mut params_of) {
                        if let Some(alts) = r {
                            words.extend(alts.iter().cloned());
                            need.push((alts, label));
                        }
                        continue;
                    }
                    if alone
                        && bound
                            .get_or_insert_with(|| spec.bound_names(root, path, *line))
                            .contains(&w)
                    {
                        // A local read from the settings (`let spec =
                        // self.config().colors.matched()`) needs the last field it
                        // reads: `colors`, which `color_specs` sets.
                        let fields: Vec<String> = rd
                            .let_value(root, path, *line, *gl, &w)
                            .and_then(|v| self_field(&v))
                            .filter(|x| usable(x))
                            .into_iter()
                            .collect();
                        if !fields.is_empty() {
                            words.extend(fields.iter().cloned());
                            need.push((fields, label));
                        }
                        continue;
                    }
                    // A field built from a conditional local: what the condition
                    // needs (`local_need`).
                    if !alone
                        && let Some(clauses) = locals
                            .entry(format!("{path}\0{w}"))
                            .or_insert_with(|| rd.local_need(root, &w, path, rows, &files))
                            .clone()
                    {
                        // A clause with a word that is no setting counts for nothing
                        // later (the setting filter below); one that is no word at all
                        // is left out here.
                        for c in clauses {
                            if c.iter().all(|x| usable(x)) {
                                words.extend(c.iter().cloned());
                                need.push((c, label.clone()));
                            }
                        }
                        continue;
                    }
                    // A call of a one-expression function needs what it reads: the
                    // setting is `max_columns`, not `exceeds_max_columns`.
                    if !alone && let Some(e) = rd.fn_expr(root, path, &w) {
                        for (x, x_alone, x_computed) in rd.set_words(&format!("if {e}")) {
                            if !x_alone && !x_computed && usable(&x) {
                                need.push((vec![x.clone()], label.clone()));
                                words.insert(x);
                            }
                        }
                    }
                    if !computed {
                        need.push((vec![w.clone()], label));
                        words.insert(w);
                    }
                }
                // A match arm on a variant (`IoStack::Enabled(v)`) needs what the
                // conditions its constructions run under need.
                if let Some(v) = rd.variant_of(gt) {
                    let alts = variants
                        .entry(v.clone())
                        .or_insert_with(|| variant_need(&v, &mut params_of))
                        .clone();
                    if let Some(alts) = alts {
                        words.extend(alts.iter().cloned());
                        need.push((alts, format!("{name} {gl}: {gt}")));
                    }
                }
            }
            wants.push((caller.as_str(), call, need));
        }
    }
    if words.is_empty() {
        return HashMap::new();
    }
    let words: Vec<String> = words.into_iter().take(64).collect();
    let setters: Vec<Vec<crate::bind::Setter>> = words
        .iter()
        .map(|w| {
            if w.starts_with('"') {
                Vec::new()
            } else {
                let mut s = setters_of(root, rd, w, rows, &files);
                s.extend(
                    rd.short_flag(root, w, rows)
                        .map(|c| (format!("\"-{c}\""), false, None)),
                );
                s
            }
        })
        .collect();
    let mask = |sets: &[bool]| {
        sets.iter()
            .enumerate()
            .filter(|(_, s)| **s)
            .fold(0u64, |m, (i, _)| m | 1 << i)
    };
    let tests: Vec<(String, usize)> = test_calls.keys().cloned().collect();
    let test_masks: Vec<u64> = rd
        .bodies_set(root, &tests, &[], &words, &setters)
        .iter()
        .map(|s| mask(s))
        .collect();
    // What each function sets anywhere (is the word a setting?), and before each call.
    let fns: Vec<&String> = fn_at.keys().collect();
    let fn_lines: Vec<(String, usize)> = fns
        .iter()
        .map(|l| (fn_at[*l].1.clone(), fn_at[*l].2))
        .collect();
    let fn_masks: HashMap<&str, u64> = fns
        .iter()
        .zip(rd.bodies_set(root, &fn_lines, &[], &words, &setters))
        .map(|(l, s)| (l.as_str(), mask(&s)))
        .collect();
    let call_lines: Vec<(String, usize)> = wants
        .iter()
        .map(|(c, _, _)| (fn_at[*c].1.clone(), fn_at[*c].2))
        .collect();
    let until: Vec<Option<usize>> = wants.iter().map(|(_, w, _)| Some(w.use_line)).collect();
    let before = rd.bodies_set(root, &call_lines, &until, &words, &setters);
    let by_tests = test_masks.iter().fold(0, |m, x| m | x);
    // Words that can be on in a test that never sets them: no setting. Asked only of
    // the words a test or a function on the walk sets (the others are none anyway).
    let set_somewhere = fn_masks.values().fold(by_tests, |m, x| m | x);
    let on_unset: u64 = words
        .iter()
        .enumerate()
        .filter(|(i, w)| {
            set_somewhere & (1 << i) != 0 && !w.starts_with('"') && rd.on_unset(root, w, text_rows)
        })
        .fold(0, |m, (i, _)| m | 1 << i);
    // caller → [(callee, [(bit, word, guard)], what the caller sets before the call)],
    // only the words that are settings there.
    type Edge<'a> = (&'a str, Vec<(u64, String, String)>, u64);
    let mut edges: HashMap<&str, Vec<Edge>> = HashMap::new();
    for ((caller, call, need), sets) in wants.into_iter().zip(before) {
        // A need of several words (callers pass different fields) passes when any is
        // set; it counts only when every word is a setting.
        let need = need
            .into_iter()
            .filter_map(|(ws, g)| {
                let mut b = 0u64;
                for w in &ws {
                    let bit = 1u64 << words.iter().position(|x| x == w)?;
                    let setting = on_unset & bit == 0
                        && (by_tests & bit != 0
                            || fn_masks.iter().any(|(l, m)| *l != caller && m & bit != 0));
                    if !setting {
                        return None;
                    }
                    b |= bit;
                }
                Some((b, ws.join(" or "), g))
            })
            .collect();
        edges
            .entry(caller)
            .or_default()
            .push((call.callee.as_str(), need, mask(&sets)));
    }
    // From (function the test calls, the settings the test sets): whether a path passes
    // every guard, else the first guard that stopped one.
    let mut memo: HashMap<(&str, u64), Option<Unset>> = HashMap::new();
    let mut out = HashMap::new();
    // Sorted, so the guard named first does not depend on hash order.
    let mut cut: Vec<&String> = cut.iter().collect();
    cut.sort();
    for ((t, calls), have) in tests.iter().zip(test_calls.values()).zip(test_masks) {
        let mut why: Option<Unset> = None;
        let mut runs = false;
        for start in calls.iter().chain(cut.iter().copied()) {
            let r = memo.entry((start.as_str(), have)).or_insert_with(|| {
                let mut first: Option<Unset> = None;
                let mut seen: HashSet<(&str, u64)> = HashSet::new();
                let mut queue = VecDeque::from([(start.as_str(), have)]);
                while let Some((node, set)) = queue.pop_front() {
                    if !seen.insert((node, set)) {
                        continue;
                    }
                    // The target, or a function whose calls the walk did not record:
                    // runs, as far as the walk knows.
                    let calls = edges.get(node).filter(|_| node != target)?;
                    for (callee, need, sets) in calls {
                        let below = set | sets;
                        match need.iter().find(|(b, _, _)| below & b == 0) {
                            Some((_, w, g)) => {
                                first.get_or_insert_with(|| (w.clone(), g.clone()));
                            }
                            None => queue.push_back((callee, below)),
                        }
                    }
                }
                // No path, and no guard to name: keep the test.
                Some(first.unwrap_or_default())
            });
            match r {
                None => runs = true,
                Some(w) if w.0.is_empty() => runs = true,
                Some(w) => {
                    why.get_or_insert_with(|| w.clone());
                }
            }
            if runs {
                break;
            }
        }
        if let (false, Some(w)) = (runs, why) {
            out.insert(t.clone(), w);
        }
    }
    out
}

/// A word that more functions than this set directly is followed no further.
const SETTERS_DIRECT: usize = 6;

/// A variant built on more lines than this is common state; its arms need nothing.
const VARIANT_BUILDS: usize = 8;

/// A function off the walk with more call sites than this: its parameter guards need
/// nothing (`passed`).
const PARAM_SITES: usize = 8;

/// How many callers up a guard on a parameter is followed (`if enabled`).
const PARAM_DEPTH: usize = 3;
/// Most setters a word gets; past it the rest are not looked for.
const SETTERS_MAX: usize = 64;

/// The functions that set `w` (`self.enable_io = true`, `.multi_line(yes)`), and the
/// functions that call one of them (`enable_all` calls `enable_io()`), up to 3 rounds,
/// each with whether it takes an argument. Test functions are left out: a test's own
/// body is read for what it sets.
fn setters_of(
    root: &Path,
    rd: &dyn Settings,
    w: &str,
    rows: &dyn Fn(&str) -> Vec<(String, usize)>,
    files: &std::collections::BTreeSet<&str>,
) -> Vec<crate::bind::Setter> {
    let mut out: Vec<crate::bind::Setter> = Vec::new();
    let mut texts: std::collections::HashMap<String, Vec<String>> = Default::default();
    let mut line_of = |p: &str, l: usize| -> String {
        texts
            .entry(p.to_string())
            .or_insert_with(|| {
                std::fs::read_to_string(root.join(p))
                    .map(|s| s.lines().map(str::to_string).collect())
                    .unwrap_or_default()
            })
            .get(l.wrapping_sub(1))
            .cloned()
            .unwrap_or_default()
    };
    // The name to look for: a value given to `w` itself, else a call of a setter (only
    // in its file for a free function).
    let mut round: Vec<crate::bind::Setter> = vec![(w.to_string(), true, None)];
    // Direct setters left out as off the walk: they still say the word is common.
    let mut elsewhere = 0usize;
    for step in 0..3 {
        let mut next = Vec::new();
        for (name, args, file) in &round {
            let lines: Vec<(String, usize)> = rows(name)
                .into_iter()
                .filter(|(p, l)| {
                    if file.as_ref().is_some_and(|f| f != p) {
                        return false;
                    }
                    let t = line_of(p, *l);
                    // A parameter or field declared (`path: &Path,`) sets nothing, but
                    // says the word is common: it counts toward `SETTERS_DIRECT`.
                    if step == 0 && files.contains(p.as_str()) && rd.declares(&t, name) {
                        elsewhere += 1;
                        return false;
                    }
                    if step == 0 || *args {
                        rd.line_sets(&t, name)
                    } else {
                        rd.calls_fn(&t, name)
                    }
                })
                .collect();
            for (lf, (p, at)) in crate::bind::enclosing_fns(root, name, &lines)
                .into_iter()
                .zip(&lines)
            {
                // A one-line function that sets it (`fn on(&mut self) { self.w = true; }`):
                // the line defines the setter.
                let (f, l) = match (lf.caller, lf.caller_line, lf.defines) {
                    (_, _, Some(_)) => (rd.bare_name(name).to_string(), *at),
                    (Some(f), Some(l), None) => rd.setter_at(root, p, f, l),
                    _ => continue,
                };
                let owner = rd.owner_of(root, p, l);
                let file = owner.is_none().then(|| p.clone());
                // A free function counts only in its file: one with no test and no
                // function of the walk (a bench, an example) credits nothing.
                if file.as_ref().is_some_and(|x| !files.contains(x.as_str())) {
                    continue;
                }
                if lf.caller_test
                    || out.iter().any(|(x, _, y)| *x == f && *y == file)
                    || out.len() >= SETTERS_MAX
                {
                    continue;
                }
                let (has_self, ps) = rd.fn_params(root, p, l).unwrap_or_default();
                // A method sets the word on its own object only: `self.config.w = ..`,
                // `self.enable_io()`. `builder.w(..)` inside `matcher_rust(&self)` sets
                // it on another value, and every caller of `matcher_rust` is no setter.
                let bare = rd.bare_name(name);
                if has_self && owner.is_some() && !rd.on_self(&line_of(p, *at), bare, step == 0) {
                    continue;
                }
                // An associated function (`RegexMatcher::new`) is called by its type's
                // name, which another crate's type can share (ripgrep's test-only
                // `RegexMatcher` in `searcher/testutil.rs`): it too counts only where
                // the walk is.
                if !has_self && owner.is_some() && !files.contains(p.as_str()) {
                    elsewhere += 1;
                    continue;
                }
                // It takes the value as an argument when the setting reads a parameter
                // (`self.config.multi_line = yes`); a constant (`.multi_line(true)`)
                // makes every call a setting.
                let t = line_of(p, *at);
                let value = t.find(bare).map_or("", |i| t.cut(i + bare.len()..));
                let args = ps.iter().any(|q| crate::bind::names_word(value, q));
                let f = rd.setter_name(owner.as_deref(), &f, has_self);
                if out.iter().any(|(x, _, y)| *x == f && *y == file) {
                    continue;
                }
                out.push((f.clone(), args, file.clone()));
                next.push((f, args, file));
            }
        }
        // A word that many functions set (`path`) names fields of many types: their
        // callers would credit every test. Only a value given to it directly counts.
        if step == 0 && out.len() + elsewhere > SETTERS_DIRECT {
            return vec![(w.to_string(), true, None)];
        }
        if next.is_empty() {
            break;
        }
        round = next;
    }
    out
}

/// The walk text lists guarded calls this many levels from the function at most: a
/// guard far up (`main` choosing the mode) holds for nearly every test, and listing
/// them all printed 41 KB for ripgrep's `quit_byte`.
const TEXT_GUARD_DEPTH: u64 = 3;
/// The most far guards a test group lists (the top of its chain first).
const CHAIN_GUARDS_SHOWN: usize = 4;

/// The text of a `tests` walk answer: the definition, the hubs, the tests grouped by
/// the chain they reach X through, then the calls near X with a guard. Tests come
/// first: agents cut the output with `| head -60`. `rfx refs X --at P:L --tests`
/// prints it, and the MCP `find_references` sends it in `walk` (`mcp::walk_reply`).
/// `json_hints`: say where `--json` has what the text leaves out (the CLI only).
pub(crate) fn walk_text(data: &Value, json_hints: bool) -> String {
    let mut out = String::new();
    let def = &data["definition"];
    let s = |v: &Value| v.as_str().unwrap_or("").to_string();
    let owner = match (def["trait"].as_str(), def["impl"].as_str()) {
        (Some(tr), Some(t)) => format!(" in impl {tr} for {t}"),
        (None, Some(t)) => format!(" in impl {t}"),
        _ => String::new(),
    };
    out.push_str(&format!(
        "definition {}:{} {} {}{owner}\n",
        s(&def["path"]),
        def["line"],
        s(&def["kind"]),
        s(&def["symbol"]),
    ));
    let functions = data["functions"]
        .as_array()
        .map_or(&[][..], |a| a.as_slice());
    let tests = data["tests"].as_object();
    let files = tests.map_or(0, |t| t.len());
    out.push_str(&format!(
        "walk to the tests: {} tests in {files} files, {} functions on the way\n",
        data["test_count"],
        functions.len()
    ));
    if let Some(n) = data["unset_count"].as_u64() {
        out.push_str(&format!(
            "left out: {n} more tests reach it only through a guard that needs a setting they never set (listed at the end). The walk checks no other guard: check the rest for the {} tests kept\n",
            data["test_count"]
        ));
    }
    if let Some(c) = data["check"].as_str() {
        out.push_str(&format!("check before you list: {c}\n"));
    }
    for h in data["hubs"].as_array().into_iter().flatten() {
        out.push_str(&format!(
            "hub: {} at {} has {} uses ({} in tests); most tests reach it, so only its uses in tests are listed\n",
            s(&h["fn"]),
            s(&h["at"]),
            h["uses"],
            h["uses_in_tests"],
        ));
    }
    // Tests grouped by the function they call, under its chain down to the target, so
    // each test shows how it gets there: shown only `sync_all`, an agent could not
    // check it and dropped the test (sonnet55-tests-walk, 2026-11-16). Shortest chains
    // first; agents cut the output with `| head -60`.
    if let Some(l) = data["likely"].as_object() {
        let words: Vec<String> = data["likely_words"]
            .as_array()
            .into_iter()
            .flatten()
            .map(s)
            .collect();
        out.push_str(&format!(
            "likely: {} of the {} tests name {} in their body (they set up what the guards near it read; the rest may not make the guards true):\n",
            data["likely_count"],
            data["test_count"],
            words.join(", "),
        ));
        for (path, lines) in l {
            let lines: Vec<String> = lines
                .as_array()
                .into_iter()
                .flatten()
                .map(|n| n.to_string())
                .collect();
            out.push_str(&format!("  {path}: {}\n", lines.join(", ")));
        }
    }
    if let Some(t) = tests.filter(|t| !t.is_empty()) {
        let chains = data["chains"].as_object();
        // With a `likely` list, only its tests keep their names: the names were 70–75 %
        // of the text, and each walk stays in the session's context for every later
        // turn (nghttp2 tune: 28 % fewer bytes). `--json` still has every name.
        let likely = data["likely"].as_object();
        let named = |path: &str, line: &Value| {
            likely.is_none_or(|l| {
                l.get(path)
                    .and_then(Value::as_array)
                    .is_some_and(|ls| ls.contains(line))
            })
        };
        type Group = std::collections::BTreeMap<String, Vec<String>>;
        let mut groups: std::collections::BTreeMap<String, Group> = Default::default();
        for (path, rows) in t {
            for r in rows.as_array().into_iter().flatten() {
                let row = if named(path, &r[0]) {
                    format!("{} {}", r[0], s(&r[1]))
                } else {
                    r[0].to_string()
                };
                groups
                    .entry(s(&r[3]))
                    .or_default()
                    .entry(path.clone())
                    .or_default()
                    .push(row);
            }
        }
        let chain = |at: &str| -> Vec<String> {
            chains
                .and_then(|c| c.get(at))
                .and_then(Value::as_array)
                .map(|a| a.iter().map(s).collect())
                .unwrap_or_default()
        };
        let mut order: Vec<(usize, String)> = groups
            .keys()
            .map(|at| (chain(at).len(), at.clone()))
            .collect();
        order.sort();
        out.push_str(if likely.is_some() && json_hints {
            "tests, grouped by the function they call (FN PATH:LINE -> ... -> target; names for the likely tests only, --json has all):\n"
        } else if likely.is_some() {
            "tests, grouped by the function they call (FN PATH:LINE -> ... -> target; names for the likely tests only):\n"
        } else {
            "tests, grouped by the function they call (FN PATH:LINE -> ... -> target):\n"
        });
        for (_, at) in order {
            let names = chain(&at);
            match names.split_first() {
                Some((first, rest)) => {
                    out.push_str(&format!("via {first} {at} -> {}\n", rest.join(" -> ")))
                }
                None => out.push_str(&format!("calling it directly ({at}):\n")),
            }
            // The guards on this chain that the list of calls near it leaves out.
            let far: Vec<String> = data["chain_guards"][&at]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|g| g[0].as_u64().is_some_and(|d| d >= TEXT_GUARD_DEPTH))
                .take(CHAIN_GUARDS_SHOWN)
                .map(|g| s(&g[1]))
                .collect();
            if !far.is_empty() {
                out.push_str(&format!(
                    "  guards {TEXT_GUARD_DEPTH}+ calls away: {}\n",
                    far.join(" | ")
                ));
            }
            for (path, rows) in &groups[&at] {
                out.push_str(&format!("  {path}: {}\n", rows.join(", ")));
            }
        }
    }
    // Tests that pass no path's guards, by the setting they miss: counts only, the
    // lines are in `--json` (`unset`).
    if let Some(u) = data["unset"].as_array() {
        out.push_str("left out (no path to it passes this guard: it needs the setting on, and the test never sets it):\n");
        for r in u {
            let files: Vec<String> = r["tests"]
                .as_object()
                .into_iter()
                .flatten()
                .map(|(p, l)| format!("{p} {}", l.as_array().map_or(0, Vec::len)))
                .collect();
            out.push_str(&format!(
                "  needs {} ({}): {} tests: {}\n",
                s(&r["needs"]),
                s(&r["guard"]),
                r["count"],
                files.join(", ")
            ));
        }
    }
    // Only the calls that carry a condition or a hop: the rest is the path, and a
    // 300-function walk printed 54 KB, which Claude Code saves to a file.
    let marked: Vec<&Value> = functions
        .iter()
        .filter(|f| {
            (f["guard"].is_string() || f["via"].is_string() || f["possible"] == json!(true))
                && f["depth"].as_u64().is_none_or(|d| d < TEXT_GUARD_DEPTH)
        })
        .collect();
    if !marked.is_empty() {
        out.push_str("calls near it with a guard or a hop (FN PATH:LINE calls CALLEE at line N; guard: the condition of that call):\n");
        for f in &marked {
            let verb = if f["via"].is_string() {
                "names"
            } else {
                "calls"
            };
            let mut line = format!(
                "  {} {}:{} {verb} {} at {}",
                s(&f["fn"]),
                s(&f["path"]),
                f["line"],
                s(&f["calls"]),
                f["use_line"],
            );
            if let Some(v) = f["via"].as_str() {
                line.push_str(&format!(" (trait hop: {v})"));
            }
            if f["possible"] == json!(true) {
                line.push_str(" (possible: the receiver's type is not written)");
            }
            if let Some(g) = f["guard"].as_str() {
                line.push_str(&format!("; guard {g}"));
            }
            out.push_str(&line);
            out.push('\n');
        }
    }
    if functions.len() > marked.len() {
        out.push_str(&format!(
            "{} more functions on the way: no condition, or {TEXT_GUARD_DEPTH}+ calls away{}\n",
            functions.len() - marked.len(),
            if json_hints {
                " (--json lists them)"
            } else {
                ""
            }
        ));
    }
    let possible = data["possible"]
        .as_array()
        .map_or(&[][..], |a| a.as_slice());
    if !possible.is_empty() {
        out.push_str(&format!(
            "possible, not walked ({} lines; the receiver's type is not written):\n",
            data["possible_count"]
        ));
        for p in possible {
            out.push_str(&format!(
                "  {}:{} calls {}{}\n",
                s(&p["path"]),
                p["line"],
                s(&p["calls"]),
                p["in"]
                    .as_str()
                    .map(|c| format!(" [in {c}]"))
                    .unwrap_or_default(),
            ));
        }
    }
    if let Some(st) = data["stopped"].as_str() {
        out.push_str(&format!("stopped early: the {st} limit was reached\n"));
    }
    out
}

/// The guard rule of the walk, in its JSON answer.
const WALK_NOTE: &str = "tests may run it; a test runs it only if it makes every guard on its way true (functions[].guard, chain_guards); it runs even if it returns at once. Keep the tests that set what a guard reads: rfx refs NAME --tests. unset: tests left out, as each path needs a setting they never set; the walk checks no other guard, so check the rest for the kept tests";

/// `check`, past [`WALK_LIKELY_MIN`] tests. Tune probes with ≤ 60 key tests whose walk
/// kept over 100 had precision 0.02–0.18 in every corpus (2026-11-28); with more key
/// tests, 0.36–0.85, so the list is checked, not cut. Sonnet 5.5 copied 104–135-test
/// lists in 7 of 96 CommonMark answers (`convert` tests behind a guard on the Markdown
/// input; the agent named the guard and wrote it did not check the inputs), and
/// 169–315-test lists in 2 of 6 trials per question on YamlDotNet.
const WALK_CHECK: &str = "the walk checked only the settings a guard needs (unset), not what each test feeds in. A guard that reads the input (the text a parser gets, a file, an argument) holds for some tests only: read the guards near it, then list only the tests whose input makes them true. Do not copy the list unchecked";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_lines_name_the_type() {
        assert!(names_parse_of(
            "s.parse::<HyperlinkFormat>().unwrap()",
            "HyperlinkFormat"
        ));
        assert!(names_parse_of(
            "format.parse::<grep::printer::HyperlinkFormat>()",
            "HyperlinkFormat"
        ));
        assert!(names_parse_of(
            "let f: HyperlinkFormat = s.parse()?;",
            "HyperlinkFormat"
        ));
        assert!(!names_parse_of(
            "let f: HyperlinkFormatError = s.parse()?;",
            "HyperlinkFormat"
        ));
        assert!(!names_parse_of(
            "s.parse::<HyperlinkFormatError>()",
            "HyperlinkFormat"
        ));
        assert!(!names_parse_of(
            "HyperlinkFormat::default()",
            "HyperlinkFormat"
        ));
    }

    #[test]
    fn a_forwarder_only_calls_on() {
        let dir = tempfile::tempdir().unwrap();
        let src = "fn park(&mut self, h: &Handle) {\n    self.inner.park(h)\n}\n\
            fn block_on(&self, f: F) -> F::Output {\n    let n = size_of::<F>();\n    if n > 9 {\n        self.block_on_inner(Box::pin(f))\n    } else {\n        self.block_on_inner(f)\n    }\n}\n\
            fn deadline(&self, t: u64) -> u64 { self.to_tick(t + 1) }\n\
            fn work(&self) {\n    self.log();\n    self.to_tick(1);\n}\n";
        std::fs::write(dir.path().join("a.rs"), src).unwrap();
        let r = dir.path();
        assert!(forwards(r, "a.rs", 1, "park"));
        assert!(forwards(r, "a.rs", 4, "block_on_inner"));
        assert!(forwards(r, "a.rs", 12, "to_tick"));
        assert!(!forwards(r, "a.rs", 13, "to_tick"), "it also logs");
        assert!(!forwards(r, "a.rs", 1, "other"));
    }

    #[test]
    fn guard_words_keep_what_a_test_can_set() {
        let bound: std::collections::HashSet<String> =
            ["start", "end", "stepper", "bytes", "rep", "min", "max"]
                .iter()
                .map(|w| w.to_string())
                .collect();
        assert!(
            guard_words("while let Some((start, end)) = stepper.next(bytes)", &bound).is_empty()
        );
        assert_eq!(
            guard_words(
                "match *rep => hir::Repetition { min, max: Some(max), .. } if min == max",
                &bound
            ),
            ["Repetition"]
        );
        assert_eq!(
            guard_words("if let Some(i) = self.config.binary.quit_byte()", &bound),
            ["config", "binary", "quit_byte"]
        );
        assert_eq!(
            guard_words("BinaryDetection::Quit(b) => return", &bound),
            ["BinaryDetection", "Quit"]
        );
        // C: a member chain on a local is its data; PHP's `$this->x` is not a local.
        let c_bound: std::collections::HashSet<String> =
            ["frame", "this"].into_iter().map(String::from).collect();
        assert_eq!(
            guard_words("switch frame->hd.type => case NGHTTP2_PRIORITY", &c_bound),
            ["switch", "case", "NGHTTP2_PRIORITY"]
        );
        assert_eq!(
            guard_words("if $this->options->strict", &c_bound),
            ["options", "strict"]
        );
    }
}
