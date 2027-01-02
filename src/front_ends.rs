//! The front-end table: every operation Reflex offers, and how the CLI (`--json`), the
//! MCP server and `rfx serve` each reach it.
//!
//! Five PRs in two days (#99, #100, #106, #108, #109) fixed one front end answering a
//! request differently from another (`.context/ORGANIC_ARCHITECTURE_RESEARCH.md`,
//! class A). This table holds the front ends to one answer:
//!
//! - [`row`] matches every [`Op`], and each [`Row`] is a struct literal with no
//!   defaults: a new operation does not compile until each front end is decided.
//! - In each row, one cell is the [`Reach::Primary`] answer. Each other front end that
//!   offers the operation is [`Reach::Held`] to it by a [`Same`] rule;
//!   [`Reach::NotOffered`] says why it does not.
//! - The tests below find every `--json` command (from clap), every MCP tool and every
//!   `rfx serve` route, and fail on one that no row names. They also check that each
//!   request parses.
//! - `tests/front_ends.rs` sends each row's requests to its front ends and holds each
//!   [`Reach::Held`] cell to its rule: with matches, with none, and on a stale index. A gap is checked too, so a fixed gap is seen;
//!   the number of gaps is pinned (`GAPS`).
//!
//! The requests name the fixture of `tests/front_ends.rs`: `alpha` (a function, its
//! uses, a comment, a string, the README), `many` (150 lines of text), `src/lib.rs`,
//! `src/util.rs` and the TypeScript import pairs. CLI searches pass
//! `--no-truncate`: the CLI cuts `preview` to 100 characters to save tokens.

/// Declares [`Op`] and [`Op::ALL`] from one list, so neither can miss a variant.
macro_rules! ops {
    ($($(#[$doc:meta])* $op:ident,)*) => {
        /// One operation: one question a front end can answer.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Op {
            $($(#[$doc])* $op,)*
        }

        impl Op {
            /// Every operation, in table order.
            pub const ALL: &[Op] = &[$(Op::$op,)*];
        }
    };
}

ops! {
    /// Full-text search, one page.
    Search,
    /// Full-text search with no `limit`: the default page.
    SearchDefaultPage,
    /// The number of matching lines.
    Count,
    /// The files that match.
    Paths,
    /// Symbol definitions.
    Symbols,
    /// A tree-sitter AST query.
    Ast,
    /// The definition and every use in code.
    FindReferences,
    /// Every matching line, path and line only.
    ListLocations,
    /// A function's uses and the tests that run it.
    Impact,
    /// What a file imports.
    Dependencies,
    /// What imports a file.
    Dependents,
    /// What a file imports, transitively.
    TransitiveDependencies,
    /// The import graph in numbers.
    AnalyzeSummary,
    /// The most-imported files.
    Hotspots,
    /// Import cycles.
    Circular,
    /// Files nothing imports.
    Unused,
    /// Groups of files connected only to each other.
    Islands,
    /// Project structure, frameworks, entry points.
    Context,
    /// Index size and file counts.
    Stats,
    /// Is the index fresh?
    Freshness,
    /// Index the project now.
    Index,
    /// Is the server up?
    Health,
    /// Every indexed file.
    ListFiles,
    /// Compact the cache.
    IndexCompact,
    /// A natural-language question, answered by an LLM.
    Ask,
    /// What changed between two snapshots.
    SnapshotDiff,
    /// The saved snapshots.
    SnapshotList,
    /// Delete old snapshots.
    SnapshotGc,
    /// The Pulse changelog.
    PulseChangelog,
    /// The Pulse site model.
    PulseModel,
    /// The Pulse glossary.
    PulseGlossary,
}

/// A CLI request: the arguments after `rfx`.
#[derive(Clone, Copy, Debug)]
pub struct Cli(pub &'static [&'static str]);

/// An MCP request: a `tools/call` tool and its `arguments` (a JSON object, as text).
#[derive(Clone, Copy, Debug)]
pub struct Mcp {
    pub tool: &'static str,
    pub args: &'static str,
}

/// An `rfx serve` request: the method, the path with its query, and the body.
#[derive(Clone, Copy, Debug)]
pub struct Serve {
    pub method: &'static str,
    pub path: &'static str,
    pub body: &'static str,
}

/// How one front end reaches one operation.
#[derive(Clone, Copy, Debug)]
pub enum Reach<R> {
    /// The answer the row's other front ends are held to.
    Primary(R),
    /// Offered, and held to the primary answer by the rule.
    Held(R, Same),
    /// Not offered: why.
    NotOffered(&'static str),
}

impl<R: Copy> Reach<R> {
    /// The request, when the front end offers the operation.
    pub fn request(&self) -> Option<R> {
        match self {
            Reach::Primary(r) | Reach::Held(r, _) => Some(*r),
            Reach::NotOffered(_) => None,
        }
    }
}

/// What "the same answer" means for a held cell. The core of an answer is what
/// `tests/front_ends.rs` keeps of it for the operation (`core`): the matches, the
/// totals, the trust verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Same {
    /// The same JSON value.
    Identical,
    /// The same core; the outer shape differs on purpose: why.
    Core(&'static str),
    /// A gap: the same core, but the value differs for no reason yet. The test checks
    /// both, so a fix is seen (the cell becomes `Identical`).
    ShapeGap(&'static str),
    /// A gap: the core differs. The test checks that it still does.
    CoreGap(&'static str),
}

impl Same {
    pub fn is_gap(self) -> bool {
        matches!(self, Same::ShapeGap(_) | Same::CoreGap(_))
    }
}

/// One operation and how each front end reaches it.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub op: Op,
    pub cli: Reach<Cli>,
    pub mcp: Reach<Mcp>,
    pub serve: Reach<Serve>,
}

impl Row {
    /// The rules of the held cells, by front end name.
    pub fn held(&self) -> Vec<(&'static str, Same)> {
        let mut out = Vec::new();
        if let Reach::Held(_, same) = self.cli {
            out.push(("cli", same));
        }
        if let Reach::Held(_, same) = self.mcp {
            out.push(("mcp", same));
        }
        if let Reach::Held(_, same) = self.serve {
            out.push(("serve", same));
        }
        out
    }
}

/// Every row, in [`Op::ALL`] order.
pub fn rows() -> Vec<Row> {
    Op::ALL.iter().map(|&op| row(op)).collect()
}

const SERVE_HAS: &str = "the HTTP API has /query, /stats, /index and /health only";
const CLI_ONLY: &str = "a CLI workflow";

const COLUMNAR: &str = "MCP answers in columns: repeated JSON keys cost an agent tokens";
const ONE_QUERY_SHAPE: &str = "`rfx query --json` keeps one shape, grouped by file, in every mode";

const fn cli(args: &'static [&'static str]) -> Cli {
    Cli(args)
}

const fn mcp(tool: &'static str, args: &'static str) -> Mcp {
    Mcp { tool, args }
}

const fn get(path: &'static str) -> Serve {
    Serve {
        method: "GET",
        path,
        body: "",
    }
}

use Reach::{Held, NotOffered, Primary};
use Same::{Core, Identical};

/// The row of `op`.
pub fn row(op: Op) -> Row {
    let row = |cli, mcp, serve| Row {
        op,
        cli,
        mcp,
        serve,
    };
    match op {
        Op::Search => row(
            Primary(cli(&[
                "query",
                "alpha",
                "--limit",
                "5",
                "--no-truncate",
                "--json",
            ])),
            Held(
                mcp("search_code", r#"{"pattern":"alpha","limit":5}"#),
                Core(COLUMNAR),
            ),
            Held(get("/query?q=alpha&limit=5"), Identical),
        ),
        Op::SearchDefaultPage => row(
            Primary(cli(&["query", "many", "--no-truncate", "--json"])),
            Held(mcp("search_code", r#"{"pattern":"many"}"#), Core(COLUMNAR)),
            Held(get("/query?q=many"), Identical),
        ),
        Op::Count => row(
            Primary(cli(&["query", "alpha", "--count", "--json"])),
            Held(
                mcp("search_code", r#"{"pattern":"alpha","mode":"count"}"#),
                Identical,
            ),
            NotOffered("/query has no count mode"),
        ),
        Op::Paths => row(
            Primary(cli(&["query", "alpha", "--paths", "--json"])),
            Held(
                mcp("search_code", r#"{"pattern":"alpha","paths":true}"#),
                Identical,
            ),
            Held(get("/query?q=alpha&paths=true"), Identical),
        ),
        Op::Symbols => row(
            Primary(cli(&[
                "query",
                "alpha",
                "--symbols",
                "--no-truncate",
                "--json",
            ])),
            Held(
                mcp("search_code", r#"{"pattern":"alpha","symbols":true}"#),
                Core(COLUMNAR),
            ),
            Held(get("/query?q=alpha&symbols=true"), Identical),
        ),
        Op::Ast => row(
            Primary(cli(&[
                "query",
                "(function_item) @f",
                "--ast",
                "--lang",
                "rust",
                "--glob",
                "src/**/*.rs",
                "--json",
            ])),
            Held(
                mcp(
                    "search_ast",
                    r#"{"pattern":"(function_item) @f","lang":"rust","glob":["src/**/*.rs"]}"#,
                ),
                Core(ONE_QUERY_SHAPE),
            ),
            NotOffered("serve runs no AST query: each one parses every selected file"),
        ),
        Op::FindReferences => row(
            Held(cli(&["refs", "alpha", "--json"]), Identical),
            Primary(mcp("find_references", r#"{"pattern":"alpha"}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::ListLocations => row(
            Held(cli(&["locations", "alpha", "--json"]), Identical),
            Primary(mcp("list_locations", r#"{"pattern":"alpha"}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::Impact => row(
            Primary(cli(&["impact", "src/lib.rs:4", "--json"])),
            NotOffered(
                "find_references with `at`, without and with `tests`, is this answer; \
                 every listed tool costs an agent tokens",
            ),
            NotOffered(SERVE_HAS),
        ),
        Op::Dependencies => row(
            Held(cli(&["deps", "src/lib.rs", "--json"]), Identical),
            Primary(mcp("get_dependencies", r#"{"path":"src/lib.rs"}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::Dependents => row(
            Held(
                cli(&["deps", "src/util.rs", "--reverse", "--json"]),
                Identical,
            ),
            Primary(mcp(
                "get_dependencies",
                r#"{"path":"src/util.rs","reverse":true}"#,
            )),
            NotOffered(SERVE_HAS),
        ),
        Op::TransitiveDependencies => row(
            Held(cli(&["deps", "a1.ts", "--depth", "2", "--json"]), Identical),
            Primary(mcp("get_dependencies", r#"{"path":"a1.ts","depth":2}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::AnalyzeSummary => row(
            Held(cli(&["analyze", "--json"]), Identical),
            Primary(mcp("analyze", r#"{"kind":"summary"}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::Hotspots => row(
            Held(cli(&["analyze", "--hotspots", "--json"]), Identical),
            Primary(mcp("analyze", r#"{"kind":"hotspots"}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::Circular => row(
            Held(cli(&["analyze", "--circular", "--json"]), Identical),
            Primary(mcp("analyze", r#"{"kind":"circular"}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::Unused => row(
            Held(cli(&["analyze", "--unused", "--json"]), Identical),
            Primary(mcp("analyze", r#"{"kind":"unused"}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::Islands => row(
            Held(
                cli(&[
                    "analyze",
                    "--islands",
                    "--limit",
                    "2",
                    "--offset",
                    "1",
                    "--json",
                ]),
                Identical,
            ),
            Primary(mcp("analyze", r#"{"kind":"islands","limit":2,"offset":1}"#)),
            NotOffered(SERVE_HAS),
        ),
        Op::Context => row(
            Primary(cli(&["context", "--json"])),
            // Every section, as the CLI's default. With none named, MCP gives 2 and a
            // `hint` (all of them cost an agent 2,000-5,000 tokens).
            Held(
                mcp(
                    "gather_context",
                    r#"{"structure":true,"file_types":true,"project_type":true,"framework":true,"entry_points":true,"test_layout":true,"config_files":true}"#,
                ),
                Identical,
            ),
            NotOffered(SERVE_HAS),
        ),
        Op::Stats => row(
            Primary(cli(&["stats", "--json"])),
            NotOffered("no tool: an agent needs freshness (check_index_status), not sizes"),
            Held(get("/stats"), Identical),
        ),
        Op::Freshness => row(
            NotOffered("every --json answer carries `status` and `can_trust_results`"),
            Primary(mcp("check_index_status", "{}")),
            NotOffered("every /query answer carries `status` and `can_trust_results`"),
        ),
        Op::Index => row(
            NotOffered(
                "`rfx index` prints text; it has no --json. Without --languages it indexes \
                 every language and clears the saved ones; index_project and POST /index \
                 without languages keep them (a refresh must not widen the index)",
            ),
            Primary(mcp("index_project", "{}")),
            Held(
                Serve {
                    method: "POST",
                    path: "/index",
                    body: "{}",
                },
                Core("each call is a new index run: `index_size_bytes` and `last_updated` move"),
            ),
        ),
        Op::Health => row(
            NotOffered("a command that runs is the answer"),
            NotOffered("the MCP `initialize` handshake is the answer"),
            Primary(get("/health")),
        ),
        Op::ListFiles => row(
            Primary(cli(&["list-files", "--json"])),
            NotOffered("search_code with paths:true lists the files that match"),
            NotOffered(SERVE_HAS),
        ),
        Op::IndexCompact => row(
            Primary(cli(&["index", "compact", "--json"])),
            NotOffered("cache upkeep, which the CLI also runs in the background"),
            NotOffered(SERVE_HAS),
        ),
        Op::Ask => row(
            Primary(cli(&["ask", "where is alpha", "--json"])),
            NotOffered("the agent is the LLM"),
            NotOffered(SERVE_HAS),
        ),
        Op::SnapshotDiff => row(
            Primary(cli(&["snapshot", "diff", "--json"])),
            NotOffered(CLI_ONLY),
            NotOffered(SERVE_HAS),
        ),
        Op::SnapshotList => row(
            Primary(cli(&["snapshot", "list", "--json"])),
            NotOffered(CLI_ONLY),
            NotOffered(SERVE_HAS),
        ),
        Op::SnapshotGc => row(
            Primary(cli(&["snapshot", "gc", "--json"])),
            NotOffered(CLI_ONLY),
            NotOffered(SERVE_HAS),
        ),
        Op::PulseChangelog => row(
            Primary(cli(&["pulse", "changelog", "--json"])),
            NotOffered(CLI_ONLY),
            NotOffered(SERVE_HAS),
        ),
        Op::PulseModel => row(
            Primary(cli(&["pulse", "model", "--json"])),
            NotOffered(CLI_ONLY),
            NotOffered(SERVE_HAS),
        ),
        Op::PulseGlossary => row(
            Primary(cli(&["pulse", "glossary", "--json"])),
            NotOffered(CLI_ONLY),
            NotOffered(SERVE_HAS),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    /// The gaps: held cells whose answer differs for no reason yet. Close one, and
    /// `tests/front_ends.rs` fails until the cell says `Identical`; then lower this.
    const GAPS: usize = 0;

    #[test]
    fn the_gap_count_is_pinned() {
        let gaps: Vec<String> = rows()
            .iter()
            .flat_map(|r| {
                r.held()
                    .into_iter()
                    .filter(|(_, same)| same.is_gap())
                    .map(move |(fe, _)| format!("{:?} {fe}", r.op))
            })
            .collect();
        assert_eq!(gaps.len(), GAPS, "the gaps changed: {gaps:?}");
    }

    #[test]
    fn each_offered_row_has_one_primary() {
        for r in rows() {
            let primaries = [
                matches!(r.cli, Primary(_)),
                matches!(r.mcp, Primary(_)),
                matches!(r.serve, Primary(_)),
            ]
            .iter()
            .filter(|p| **p)
            .count();
            assert_eq!(primaries, 1, "{:?}: one cell must be Primary", r.op);
        }
    }

    /// The `--json` commands, as their subcommand path (`["snapshot", "diff"]`).
    fn json_commands(cmd: &clap::Command, path: Vec<String>, out: &mut Vec<Vec<String>>) {
        if cmd.get_arguments().any(|a| a.get_long() == Some("json")) {
            out.push(path.clone());
        }
        for sub in cmd.get_subcommands() {
            let mut p = path.clone();
            p.push(sub.get_name().to_string());
            json_commands(sub, p, out);
        }
    }

    /// A new `--json` command answers something: a row must say which operation, and
    /// whether MCP and serve answer it too.
    #[test]
    fn every_json_command_has_a_row() {
        let mut commands = Vec::new();
        json_commands(&crate::cli::Cli::command(), Vec::new(), &mut commands);
        assert!(
            commands.len() >= 10,
            "clap walk found too few: {commands:?}"
        );
        let rows = rows();
        for command in commands {
            let found = rows.iter().any(|r| {
                r.cli.request().is_some_and(|Cli(args)| {
                    args.len() > command.len()
                        && args.iter().zip(&command).all(|(a, c)| a == c)
                        && args.contains(&"--json")
                })
            });
            assert!(
                found,
                "`rfx {} --json` is in no row of src/front_ends.rs: add one, and say \
                 whether MCP and rfx serve answer it",
                command.join(" ")
            );
        }
    }

    #[test]
    fn every_cli_request_parses() {
        use clap::Parser;
        for r in rows() {
            if let Some(Cli(args)) = r.cli.request() {
                let argv = std::iter::once("rfx").chain(args.iter().copied());
                if let Err(e) = crate::cli::Cli::try_parse_from(argv) {
                    panic!("{:?}: rfx {args:?} does not parse: {e}", r.op);
                }
            }
        }
    }

    /// A new MCP tool (listed or hidden) answers something: a row must name it.
    #[test]
    fn every_mcp_tool_has_a_row() {
        let rows = rows();
        let tools = crate::mcp::tool_names();
        assert!(tools.len() >= 9, "{tools:?}");
        for tool in tools {
            assert!(
                rows.iter()
                    .any(|r| r.mcp.request().is_some_and(|m| m.tool == tool)),
                "MCP tool `{tool}` is in no row of src/front_ends.rs"
            );
        }
    }

    #[test]
    fn every_mcp_request_is_valid() {
        for r in rows() {
            if let Some(m) = r.mcp.request() {
                let args: serde_json::Value = serde_json::from_str(m.args)
                    .unwrap_or_else(|e| panic!("{:?}: args are not JSON: {e}", r.op));
                if let Err(e) = crate::mcp::check_arguments(m.tool, args) {
                    panic!("{:?}: {} {}: {e}", r.op, m.tool, m.args);
                }
            }
        }
    }

    /// A new `rfx serve` route answers something: a row must name it. Each request
    /// names a route, and a `/query` request parses.
    #[test]
    fn every_serve_route_has_a_row() {
        let routes = crate::cli::serve_routes();
        assert!(routes.len() >= 4, "{routes:?}");
        let rows = rows();
        for (method, path) in &routes {
            assert!(
                rows.iter().any(|r| {
                    r.serve.request().is_some_and(|s| {
                        s.method == *method && s.path.split('?').next() == Some(path)
                    })
                }),
                "`{method} {path}` is in no row of src/front_ends.rs"
            );
        }
        for r in &rows {
            if let Some(s) = r.serve.request() {
                let route = s.path.split('?').next().unwrap();
                assert!(
                    routes.iter().any(|(m, p)| *m == s.method && p == route),
                    "{:?}: `{} {}` is no route",
                    r.op,
                    s.method,
                    s.path
                );
                if let Some((_, query)) = s.path.split_once('?')
                    && let Err(e) = crate::cli::check_serve_query(query)
                {
                    panic!("{:?}: {}: {e}", r.op, s.path);
                }
            }
        }
    }
}
