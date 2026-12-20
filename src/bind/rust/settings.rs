//! The Rust readers of the setting check (`unset`, `bind::settings`): Rust guard text
//! (`if x.w`, `unless x.w.is_none()`, `let Some(p) = x.w`), what a body sets
//! (`.w(true)`, `w: v`, `self.w = v`, a clap flag), collections that must not be
//! empty, locals built under a condition, and match arms on a project enum's variants.

use std::collections::BTreeSet;
use std::path::Path;

use crate::bind::model::Setter;
use crate::bind::settings::{
    Rows, Settings, last_name, self_field, self_path_before, split_top, unwrap_parens,
};

/// The Rust readers.
pub(crate) struct RustSettings;

pub(crate) static RUST_SETTINGS: RustSettings = RustSettings;

impl Settings for RustSettings {
    fn set_words(&self, guard: &str) -> Vec<(String, bool, bool)> {
        set_words(guard)
    }

    /// A field (`cfg.enable_io`), or a parameter passed on; not `!x`, `a == b`, `f(x)`.
    fn passed_name(&self, arg: &str) -> Option<(String, bool)> {
        let (x, alone, computed) = last_name(arg.trim_start_matches(['&', '*']))?;
        if computed || arg.starts_with('!') || arg.contains("==") {
            return None;
        }
        Some((x, alone))
    }

    fn bodies_set(
        &self,
        root: &Path,
        lines: &[(String, usize)],
        until: &[Option<usize>],
        words: &[String],
        setters: &[Vec<Setter>],
    ) -> Vec<Vec<bool>> {
        super::bodies_set(root, lines, until, words, setters)
    }

    fn line_sets(&self, line: &str, w: &str) -> bool {
        super::line_sets(line, w)
    }

    fn calls_fn(&self, body: &str, f: &str) -> bool {
        super::calls_fn(body, f)
    }

    fn declares(&self, line: &str, w: &str) -> bool {
        super::declares(line, w)
    }

    fn fn_params(&self, root: &Path, path: &str, line: usize) -> Option<(bool, Vec<String>)> {
        super::fn_params(root, path, line)
    }

    /// By position: a path call (`Type::name(recv, …)`) passes the receiver first.
    fn call_arg(
        &self,
        root: &Path,
        path: &str,
        line: usize,
        name: &str,
        (i, _): (usize, &str),
        has_self: bool,
    ) -> Option<String> {
        let (path_call, args) = super::call_args(root, path, line, name)?;
        args.get(i + usize::from(path_call && has_self)).cloned()
    }

    fn owner_of(&self, root: &Path, path: &str, line: usize) -> Option<String> {
        super::impl_of(root, path, line)
    }

    fn on_self(&self, line: &str, w: &str, direct: bool) -> bool {
        if direct {
            self_path_before(line, w)
        } else {
            line.contains(&format!("self.{w}(")) || line.contains(&format!("Self::{w}("))
        }
    }

    /// An associated function is called by its type's name (`RegexMatcher::new`).
    fn setter_name(&self, owner: Option<&str>, f: &str, has_self: bool) -> String {
        match owner {
            Some(t) if !t.is_empty() && !has_self => format!("{t}::{f}"),
            _ => f.to_string(),
        }
    }

    fn bare_name<'a>(&self, name: &'a str) -> &'a str {
        name.rsplit("::").next().unwrap_or(name)
    }

    fn let_value(
        &self,
        root: &Path,
        path: &str,
        from: usize,
        until: usize,
        name: &str,
    ) -> Option<String> {
        super::let_value(root, path, from, until, name)
    }

    /// Without a trailing `.map_or(false, …)`: `exceeds_max_columns` needs `max_columns`.
    fn fn_expr(&self, root: &Path, path: &str, name: &str) -> Option<String> {
        let e = super::fn_expr(root, path, name)?;
        Some(e.split(".map_or(false,").next().unwrap_or(&e).to_string())
    }

    fn needs_filled(&self, g: &str, w: &str) -> bool {
        [format!("{w}().is_empty()"), format!("{w}.is_empty()")]
            .iter()
            .any(|x| g.contains(x.as_str()))
    }

    fn fill_need(
        &self,
        root: &Path,
        w: &str,
        rows: Rows,
        files: &BTreeSet<&str>,
    ) -> Option<Vec<Vec<String>>> {
        fill_need(root, w, rows, files)
    }

    fn local_need(
        &self,
        root: &Path,
        w: &str,
        here: &str,
        rows: Rows,
        files: &BTreeSet<&str>,
    ) -> Option<Vec<Vec<String>>> {
        local_need(root, w, here, rows, files)
    }

    fn variant_of(&self, g: &str) -> Option<String> {
        variant_of(g)
    }

    fn short_flag(&self, root: &Path, w: &str, rows: Rows) -> Option<char> {
        short_flag(root, w, rows)
    }
}

/// The names a guard needs on (`Some`, `true`): `if x.w`, `if x.w()`, `while x.w`,
/// `let Some(p) = x.w`, `unless x.w.is_none()`, `else of if !x.w`, each part of `a && b`.
/// A part with `||`, a comparison or a `!` needs nothing a test can name. A setting is
/// off by default (`line_terminator: None`), so a test that never sets it does not pass.
/// Each name comes with whether it stands alone (`enabled`: only such a name can be a
/// local of the function, not `path` in `let Some(path) = self.std.path()`) and whether
/// it is a call with arguments (`exceeds_max_columns(line)`: a computation, which a test
/// does not set; what it reads may be a setting).
fn set_words(g: &str) -> Vec<(String, bool, bool)> {
    let (negated, c) = if let Some(c) = g.strip_prefix("else of if ") {
        (true, c)
    } else if let Some(c) = g.strip_prefix("unless ") {
        (true, c)
    } else if let Some(c) = g.strip_prefix("if ").or_else(|| g.strip_prefix("while ")) {
        (false, c)
    } else if g.starts_with("let ") {
        (false, g)
    } else {
        return Vec::new();
    };
    if let Some(rest) = c.strip_prefix("let ") {
        if negated || !rest.starts_with("Some(") {
            return Vec::new();
        }
        return rest
            .split_once(" = ")
            .and_then(|(_, x)| last_name(x))
            .into_iter()
            .collect();
    }
    let (join, other) = if negated { ("||", "&&") } else { ("&&", "||") };
    if c.contains(other) {
        return Vec::new();
    }
    let compares = |p: &str| {
        ["==", "!=", "<", ">", " % ", " + ", " - ", " * ", " / "]
            .iter()
            .any(|o| p.contains(o))
    };
    c.split(join)
        .filter_map(|p| {
            let p = p.trim();
            if compares(p) {
                return None;
            }
            // A collection that must not be empty (`else of if x.matches().is_empty()`):
            // what fills it is the setting (`unset_tests`).
            if negated {
                let x = p
                    .strip_prefix('!')
                    .or_else(|| p.strip_suffix(".is_none()"))
                    .or_else(|| p.strip_suffix(".is_empty()"))?;
                last_name(x)
            } else {
                if let Some(x) = p
                    .strip_prefix('!')
                    .and_then(|x| x.strip_suffix(".is_empty()"))
                {
                    return last_name(x);
                }
                if p.starts_with('!') || p.ends_with(".is_none()") {
                    return None;
                }
                last_name(p.strip_suffix(".is_some()").unwrap_or(p))
            }
        })
        .collect()
}

/// The setting one part of a condition needs on: `self.config.column` → `column`,
/// `!self.config.colors.matched().is_none()` → `colors`; None for a negation or a
/// comparison.
fn factor_word(f: &str) -> Option<String> {
    let f = unwrap_parens(f);
    if ["==", "!=", "<", ">"].iter().any(|o| f.contains(o)) {
        return None;
    }
    // A presence test (`is_none`, `is_some`) needs the last field read; any other part
    // needs its last name, as in `set_words`: `self.wtr.borrow().supports_color()` needs
    // `supports_color`, which no test sets.
    let presence = if let Some(x) = f.strip_prefix('!') {
        Some(unwrap_parens(x).strip_suffix(".is_none()")?)
    } else if f.ends_with(".is_none()") {
        return None;
    } else {
        f.strip_suffix(".is_some()")
    };
    if let Some(base) = presence
        && base.starts_with("self.")
    {
        return self_field(base);
    }
    let (w, alone, computed) = last_name(presence.unwrap_or(f))?;
    (!alone && !computed).then_some(w)
}

/// Most clauses [`or_clauses`] makes.
const OR_CLAUSES: usize = 8;

/// What an `a || (b && c) || d` needs, as clauses that each need one of their words:
/// `[a, b, d]` and `[a, c, d]`. A part of an `&&` with no setting is left out (the
/// need is then weaker); a part of the `||` with none means it needs nothing (None).
fn or_clauses(e: &str) -> Option<Vec<Vec<String>>> {
    let terms = split_top(e, "||");
    if terms.len() < 2 {
        return None;
    }
    let mut cnf: Vec<Vec<String>> = vec![Vec::new()];
    for t in terms {
        let ws: Vec<String> = split_top(unwrap_parens(t), "&&")
            .into_iter()
            .filter_map(factor_word)
            .collect();
        if ws.is_empty() {
            return None;
        }
        cnf = cnf
            .iter()
            .flat_map(|c| {
                ws.iter().map(move |w| {
                    let mut c = c.clone();
                    if !c.contains(w) {
                        c.push(w.clone());
                    }
                    c
                })
            })
            .collect();
        if cnf.len() > OR_CLAUSES {
            return None;
        }
    }
    Some(cnf)
}

/// Most lines that fill a collection [`fill_need`] reads.
const FILL_SITES: usize = 4;

/// What a collection that must not be empty needs (`else of if self.sunk.matches()
/// .is_empty()`): the conditions of the lines in the walk's files that fill it
/// (`matches.push(…)` in ripgrep's `record_matches`, under `if
/// !self.needs_match_granularity { return }`). A field named like a method of its file
/// (`needs_match_granularity`) holds what the method returns, so it needs what the
/// method's `||` needs. None: no filler, or one with no condition.
fn fill_need(root: &Path, w: &str, rows: Rows, files: &BTreeSet<&str>) -> Option<Vec<Vec<String>>> {
    let fills = [".push(", ".extend(", ".insert("].map(|f| format!("{w}{f}"));
    let lines: Vec<(String, usize)> = rows(w)
        .into_iter()
        .filter(|(p, l)| {
            files.contains(p.as_str())
                && std::fs::read_to_string(root.join(p))
                    .ok()
                    .and_then(|s| {
                        s.lines()
                            .nth(l - 1)
                            .map(|t| fills.iter().any(|f| t.contains(f.as_str())))
                    })
                    .unwrap_or(false)
        })
        .collect();
    if lines.is_empty() || lines.len() > FILL_SITES {
        return None;
    }
    // One filler or another: the clauses of each, joined pairwise.
    let mut cnf: Option<Vec<Vec<String>>> = None;
    for ((p, _), ((cond, exits), outer)) in
        lines.iter().zip(super::guard_parts_outer(root, w, &lines))
    {
        let mut mine: Vec<Vec<String>> = Vec::new();
        for (_, gt) in cond.iter().chain(&exits).chain(&outer) {
            for (x, alone, computed) in set_words(gt) {
                if alone || computed {
                    continue;
                }
                match super::fn_tail(root, p, &x).and_then(|e| or_clauses(&e)) {
                    Some(cs) => mine.extend(cs),
                    None => mine.push(vec![x]),
                }
            }
        }
        if mine.is_empty() {
            return None;
        }
        cnf = Some(match cnf {
            None => mine,
            Some(prev) => or_join(&prev, &mine)?,
        });
    }
    cnf
}

/// One need or another, as clauses: each clause of `a` joined with each of `b`. None
/// past [`OR_CLAUSES`].
fn or_join(a: &[Vec<String>], b: &[Vec<String>]) -> Option<Vec<Vec<String>>> {
    let mut out = Vec::new();
    for x in a {
        for y in b {
            let mut c = x.clone();
            c.extend(y.iter().filter(|w| !x.contains(w)).cloned());
            out.push(c);
        }
    }
    (out.len() <= OR_CLAUSES).then_some(out)
}

/// Most `let w = if …` lines [`local_need`] reads.
const LOCAL_SITES: usize = 4;

/// What a field needs when the walk's files build it from a local that is on only
/// under a condition: `let stats = if self.config.stats ||
/// self.config.kind.requires_stats() { Some(Stats::new()) } else { None };` in
/// ripgrep's `SummaryBuilder::sink_with_path` needs `stats` or `requires_stats`.
/// `requires_stats` is no setting, so the need counts for nothing, and
/// `count_matches` (`SummaryKind::CountMatches`) is kept; a `let` sets nothing
/// (`bind::sets_word`), so it was left out (held-out check, 2026-11-22). The lines in
/// the guard's own file, else in the walk's files: `StandardSink::finish` reads the
/// `stats` that `StandardBuilder` builds, not the summary printer's. Several such lines:
/// one or another. None: no such line, or one this cannot read.
fn local_need(
    root: &Path,
    w: &str,
    here: &str,
    rows: Rows,
    files: &BTreeSet<&str>,
) -> Option<Vec<Vec<String>>> {
    let off = |b: &str| {
        let b = b.trim().trim_start_matches('{').trim();
        b.starts_with("None") || b.starts_with("false")
    };
    // The lines that are the `let` itself: `let_value` reads the last one before its
    // end, so a line above it would read it again.
    let is_let = |p: &str, l: usize| {
        std::fs::read_to_string(root.join(p))
            .ok()
            .and_then(|s| s.lines().nth(l - 1).map(str::to_string))
            .is_some_and(|t| {
                let t = t.trim_start().strip_prefix("let ").unwrap_or("");
                let t = t.strip_prefix("mut ").unwrap_or(t);
                t.strip_prefix(w)
                    .is_some_and(|r| r.starts_with([' ', ':', '=']))
            })
    };
    let mut lets: Vec<(String, String)> = rows(w)
        .into_iter()
        .filter(|(p, l)| files.contains(p.as_str()) && is_let(p, *l))
        .filter_map(|(p, l)| {
            let v = super::let_value(root, &p, l, l + LET_LINES, w)?;
            Some((p, v.strip_prefix("if ")?.to_string()))
        })
        .collect();
    // The same condition twice (`sink` and `sink_with_path`) is one.
    lets.sort();
    lets.dedup();
    let mine_only = lets.iter().any(|(p, _)| p == here);
    let mut cnf: Option<Vec<Vec<String>>> = None;
    let mut sites = 0;
    for (p, rest) in &lets {
        if mine_only && p != here {
            continue;
        }
        // The condition ends at the first `{` outside brackets.
        let mut depth = 0i32;
        let open = rest.char_indices().find_map(|(i, c)| {
            match c {
                '(' | '[' => depth += 1,
                ')' | ']' => depth -= 1,
                '{' if depth == 0 => return Some(i),
                _ => {}
            }
            None
        })?;
        let (cond, branches) = rest.split_at(open);
        let (then_, else_) = branches.rsplit_once("else")?;
        if off(then_) || !off(else_) {
            return None;
        }
        sites += 1;
        if sites > LOCAL_SITES {
            return None;
        }
        let cond = cond.trim();
        let mut mine = or_clauses(cond).or_else(|| factor_word(cond).map(|x| vec![vec![x]]))?;
        // A method true for some variants only (`kind.requires_stats()`) needs one of
        // them: a test names the variant it builds with (`SummaryKind::CountMatches`).
        for c in &mut mine {
            *c = c
                .iter()
                .flat_map(|x| {
                    std::iter::once(here)
                        .chain(files.iter().copied())
                        .find_map(|f| super::true_variants(root, f, x))
                        .unwrap_or_else(|| vec![x.clone()])
                })
                .collect();
            c.dedup();
        }
        cnf = Some(match cnf {
            None => mine,
            Some(prev) => or_join(&prev, &mine)?,
        });
    }
    cnf
}

/// Most lines a `let … = if …` value [`local_need`] joins.
const LET_LINES: usize = 12;

/// The variant a match arm or `if let` guard tests (`match self => IoStack::Enabled(v)`:
/// `IoStack::Enabled`), when it is a project enum's: not `Some`, `Ok`, `Poll::Ready`.
fn variant_of(g: &str) -> Option<String> {
    let pat = if let Some((_, p)) = g.split_once(" => ") {
        p
    } else {
        let r = g
            .strip_prefix("if let ")
            .or_else(|| g.strip_prefix("while let "))?;
        r.split(" = ").next()?
    };
    if pat.contains('|') {
        return None;
    }
    let (ty, rest) = pat.trim_start_matches('&').split_once("::")?;
    let var: String = rest
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    let named = |s: &str| {
        s.starts_with(|c: char| c.is_ascii_uppercase())
            && s.chars().all(|c| c.is_alphanumeric() || c == '_')
    };
    let std = [
        "Poll", "Option", "Result", "Ordering", "Cow", "Self", "Bound", "Entry",
    ];
    (named(ty) && named(&var) && !std.contains(&ty)).then(|| format!("{ty}::{var}"))
}

/// The short flag clap gives the field `w` (`#[arg(short = 's', long = "side-by-side")]`
/// above `pub side_by_side: SideBySide`). A test that passes `"-s"` sets `w`: delta's
/// `test_diff_header_relative_paths`.
fn short_flag(root: &Path, w: &str, rows: Rows) -> Option<char> {
    for (p, l) in rows(w) {
        let Ok(text) = std::fs::read_to_string(root.join(&p)) else {
            continue;
        };
        let lines: Vec<&str> = text.lines().collect();
        if !lines
            .get(l.wrapping_sub(1))
            .is_some_and(|t| super::declares(t, w))
        {
            continue;
        }
        // The attribute lines right above the field, up to the previous item.
        for t in lines[..l - 1].iter().rev().take(20) {
            let t = t.trim();
            if t.is_empty() || (t.ends_with(',') && t.starts_with("pub ")) || t.ends_with(';') {
                break;
            }
            if let Some(r) = t.split_once("short = '").map(|(_, r)| r) {
                let mut cs = r.chars();
                if let (Some(c), Some('\'')) = (cs.next(), cs.next())
                    && c.is_ascii_alphanumeric()
                {
                    return Some(c);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn last_name_takes_the_name_after_a_wide_char() {
        // delta's `process.rs` has `…` in a guard; a byte slice inside it panicked.
        assert_eq!(
            last_name("x…args"),
            Some(("args".to_string(), false, false))
        );
        assert_eq!(last_name("…len(a)"), Some(("len".to_string(), false, true)));
        assert_eq!(
            last_name("self.flag"),
            Some(("flag".to_string(), false, false))
        );
    }

    #[test]
    fn set_words_are_the_settings_a_guard_needs_on() {
        let w = |g: &str| -> Vec<String> { set_words(g).into_iter().map(|(w, ..)| w).collect() };
        assert_eq!(
            w("unless chir.config().line_terminator.is_none()"),
            ["line_terminator"]
        );
        assert_eq!(
            w("if self.multi_line() && !self.is_context()"),
            ["multi_line"]
        );
        assert_eq!(w("else of if !self.config().trim_ascii"), ["trim_ascii"]);
        assert_eq!(w("let Some(path) = self.std.path()"), ["path"]);
        assert_eq!(w("if let Some(i) = self.config.quit_byte()"), ["quit_byte"]);
        assert_eq!(
            w("if self.exceeds_max_columns(&bytes[line])"),
            ["exceeds_max_columns"]
        );
        assert_eq!(
            set_words("if enabled"),
            [("enabled".to_string(), true, false)]
        );
        assert_eq!(
            set_words("if self.include(&label)"),
            [("include".to_string(), false, true)]
        );
        // Nothing a test can name: either side, a comparison, the negation of a part.
        assert!(w("else of if self.multi_line() && !self.is_context()").is_empty());
        assert!(w("unless signal < 0 || FORBIDDEN.contains(&signal)").is_empty());
        assert!(w("if !buf.is_empty() || dst.remaining() == 0").is_empty());
        assert!(w("if fut_size > BOX_FUTURE_THRESHOLD").is_empty());
        assert!(w("unless self.binary_byte_offset.is_some()").is_empty());
        assert!(w("match &self.kind => Kind::MultiThread").is_empty());
        // A collection that must not be empty: what fills it decides (`fill_need`).
        assert_eq!(w("else of if self.sunk.matches().is_empty()"), ["matches"]);
        assert_eq!(w("if !self.patterns.is_empty()"), ["patterns"]);
    }

    #[test]
    fn an_or_needs_one_word_of_each_clause() {
        let e = "((self.wtr.borrow().supports_color()) && (!self.config.colors.matched().is_none())) \
                 || self.config.column || self.config.replacement.is_some() || self.config.stats";
        assert_eq!(
            or_clauses(e).unwrap(),
            [
                ["supports_color", "column", "replacement", "stats"],
                ["colors", "column", "replacement", "stats"]
            ]
        );
        // A part with no setting: the `||` needs nothing.
        assert_eq!(or_clauses("self.config.column || !self.quiet"), None);
        assert_eq!(or_clauses("self.config.column || n > 1"), None);
        assert_eq!(or_clauses("self.config.column"), None);
        assert_eq!(
            self_field("self.config().colors.matched()").as_deref(),
            Some("colors")
        );
        assert_eq!(self_field("self.wtr.borrow()").as_deref(), Some("wtr"));
        assert_eq!(self_field("self.find(x).colors"), None);
        assert_eq!(self_field("other.colors"), None);
    }

    #[test]
    fn a_match_arm_on_a_project_variant_names_it() {
        assert_eq!(
            variant_of("match self => IoStack::Enabled(v)").as_deref(),
            Some("IoStack::Enabled")
        );
        assert_eq!(
            variant_of("match &self.kind => Kind::MultiThread").as_deref(),
            Some("Kind::MultiThread")
        );
        assert_eq!(
            variant_of("if let TimeDriver::Enabled { driver } = d").as_deref(),
            Some("TimeDriver::Enabled")
        );
        assert_eq!(variant_of("match x => Poll::Ready(v)"), None);
        assert_eq!(variant_of("match x => Some(v)"), None);
        assert_eq!(variant_of("match x => A::B | A::C"), None);
        assert_eq!(variant_of("unless x.is_none()"), None);
    }

    #[test]
    fn a_method_sets_a_word_only_on_its_own_object() {
        assert!(self_path_before(
            "        self.config.line_terminator = Some(t);",
            "line_terminator"
        ));
        assert!(self_path_before("        self.enable_io();", "enable_io"));
        assert!(!self_path_before(
            "    builder.line_terminator(Some(b'\\n'));",
            "line_terminator"
        ));
        assert!(!self_path_before(
            "    b.line_terminator(self.config.line_term);",
            "line_terminator"
        ));
        assert!(!self_path_before(
            "    self.line_terminator_x = 1;",
            "line_terminator"
        ));
    }
}
