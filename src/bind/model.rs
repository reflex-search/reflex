//! What a language spec answers, the same for every language: the verdict on a line
//! that names `X`, the definition at `at`, the function a line is in, and guards.

use anyhow::{Result, bail};
use serde::Serialize;

/// What one line that names `X` refers to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Other,
    Possible,
    This,
}

/// A function (or trait method declaration) named `X`.
#[derive(Clone, Debug, PartialEq)]
pub struct Def {
    pub path: String,
    pub line: usize,
    /// The `impl` block's type, or the trait's name for a method declared in a trait.
    pub impl_type: Option<String>,
    /// In a trait, or in an `impl Trait for Type` block.
    pub in_trait: bool,
    /// The trait of an `impl Trait for Type` block (`Sink` for `impl Sink for JSONSink`).
    pub trait_impl: Option<String>,
    pub has_self: bool,
    /// Not in an `impl` or a trait.
    pub free: bool,
    pub krate: String,
    pub module: Vec<String>,
    pub(crate) first_row: usize,
    pub(crate) last_row: usize,
}

/// One line and what it refers to.
#[derive(Clone, Debug, Serialize)]
pub struct BoundLine {
    pub path: String,
    pub line: usize,
    pub verdict: Verdict,
    /// The function the use is in.
    pub caller: Option<String>,
    /// The line of that function's name (`[in f:LINE]`): the next `--at` when an
    /// agent walks callers up. None for a `macro_rules!` body.
    pub caller_line: Option<usize>,
    /// The caller is a test function (`#[test]`, `#[tokio::test]`, `#[x::test]`).
    pub caller_test: bool,
    /// A `use` line: it names the function but does not call it.
    pub import: bool,
    /// A `Possible` line that calls through an interface the target's type satisfies
    /// (Go `r.ServeHTTP` with `r http.Handler`): the tests walk follows it as a call.
    /// On a `This` line (Ruby): a call that is the target's only for some runtime
    /// classes (`strict2_parse(markup)` in a module a base class includes); the walk
    /// asks the tests for them (`Spec::dispatch_needs`).
    pub dispatch: bool,
    /// A `This` line that stores the function in a field or a map without calling it
    /// (Go `ptr.procFun[termEqual] = algo.EqualMatch`), or only compares it (TypeScript
    /// `=== errorHandler`): the callers of the function it is in do not run it, so the
    /// tests walk does not go up from it.
    pub stored: bool,
}

pub struct Binding {
    pub target: Def,
    /// Every input line except the target's own definition line, in input order.
    pub lines: Vec<BoundLine>,
}

/// What plain `rfx refs X` knows of one line, from the language's syntax tree.
#[derive(Clone, Debug, Default)]
pub struct LineFn {
    /// The function the line's first `name` is in (`[in f]`).
    pub caller: Option<String>,
    /// The line of that function's name. None for a macro.
    pub caller_line: Option<usize>,
    /// The caller is a test function (`#[test]`, `#[tokio::test]`, `#[x::test]`).
    pub caller_test: bool,
    /// The line defines a function named `name`: `Some("Method")` in an `impl` or a
    /// trait, else `Some("Function")`. It sees definitions inside item-level macros
    /// (`cfg_rt! { … }`), which the symbol cache misses.
    pub defines: Option<&'static str>,
}

/// Parse `path:line`.
pub fn parse_at(at: &str) -> Result<(String, usize)> {
    let Some((path, line)) = at.rsplit_once(':') else {
        bail!("at: expected path:line, got {at:?}");
    };
    let line: usize = line
        .trim()
        .parse()
        .map_err(|_| anyhow::anyhow!("at: expected path:line, got {at:?}"))?;
    let path = path.trim().trim_start_matches("./").to_string();
    Ok((path, line))
}

/// The condition a line runs under, inside its function: the innermost `if` or
/// `while` condition, `match` arm, or left side of `&&` / `||` around the first
/// whole-word `name` on the line. `(line of the construct, its source line trimmed)`.
pub type Guard = (usize, String);

/// For each line: the condition around it, and the early exits before it (nearest
/// first, at most `rust::EXIT_GUARDS`).
pub type GuardParts = (Option<Guard>, Vec<Guard>);

/// A function that sets a word: its name (`Runtime::new` for an associated function
/// with no `self`, which calls name with its type), whether it takes an argument, and
/// its file when it is a free function (a call counts only in that file).
pub type Setter = (String, bool, Option<String>);
