//! Which publish steps run, for each way a release (or a pull request) reaches
//! `.github/workflows/publish-packages.yml`.
//!
//! A pull request cannot dry-run this workflow: its jobs depend on events a pull request
//! does not send (a tag push, `workflow_run` from one). Four release fixes were trigger
//! bugs found only at a release. This test plays each story as GitHub sends it, reads the
//! real workflow, evaluates its `on:` filters and every `if:`, runs the bash steps that set
//! outputs (the tag and prerelease checks), and counts the steps that run `cargo publish`,
//! `npm publish` and the Homebrew tap push.
//!
//! What GitHub does, learned from those fixes, is written into the stories and the rules:
//! - The Release workflow creates the release with `GITHUB_TOKEN`, so no `release` event
//!   fires (a20908b). The tag release story has no `release` event, and a check holds
//!   release.yml to `GITHUB_TOKEN`.
//! - crates.io Trusted Publishing refuses a token minted for `workflow_run` (808b821).
//! - Release runs on every pull request, and its end fires `workflow_run` with the PR's
//!   branch as `head_branch` (3b416fe).
//! - A `branches` filter on `workflow_run` never matches a run a tag push started
//!   (2efd6f7).
//!
//! `each_past_publish_bug_is_caught` puts each of those bugs back into the workflow's text
//! and checks that this test fails on it.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Map, Value, json};
use yaml_rust2::{Yaml, YamlLoader};

const PUBLISH: &str = ".github/workflows/publish-packages.yml";
const RELEASE: &str = ".github/workflows/release.yml";

fn read(rel: &str) -> String {
    std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)).unwrap()
}

// ---------------------------------------------------------------- expressions

/// GitHub's truthiness: false, 0, "", null are false.
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        _ => true,
    }
}

fn number(v: &Value) -> f64 {
    match v {
        Value::Null => 0.0,
        Value::Bool(b) => f64::from(u8::from(*b)),
        Value::Number(n) => n.as_f64().unwrap_or(f64::NAN),
        Value::String(s) if s.trim().is_empty() => 0.0,
        Value::String(s) => s.trim().parse().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// GitHub's `==`: strings ignore case; other mixed types compare as numbers.
fn equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::String(x), Value::String(y)) => x.eq_ignore_ascii_case(y),
        (Value::Null, Value::Null) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Object(_) | Value::Array(_), _) | (_, Value::Object(_) | Value::Array(_)) => a == b,
        _ => number(a) == number(b),
    }
}

/// The text a value interpolates to in a `run:` script.
fn text(v: &Value) -> String {
    match v {
        Value::Null => String::new(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Str(String),
    Num(f64),
    Ident(String),
    Op(&'static str),
}

fn tokens(src: &str) -> Vec<Tok> {
    let c: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '\'' {
            let mut s = String::new();
            i += 1;
            loop {
                assert!(i < c.len(), "unclosed string in {src:?}");
                if c[i] == '\'' {
                    if c.get(i + 1) == Some(&'\'') {
                        s.push('\'');
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                s.push(c[i]);
                i += 1;
            }
            out.push(Tok::Str(s));
        } else if ch.is_ascii_digit() {
            let start = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            out.push(Tok::Num(
                c[start..i].iter().collect::<String>().parse().unwrap(),
            ));
        } else if ch.is_alphabetic() || ch == '_' {
            let start = i;
            while i < c.len() && (c[i].is_alphanumeric() || matches!(c[i], '_' | '-' | '.')) {
                i += 1;
            }
            out.push(Tok::Ident(c[start..i].iter().collect()));
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            let op = match two.as_str() {
                "==" => Some("=="),
                "!=" => Some("!="),
                "&&" => Some("&&"),
                "||" => Some("||"),
                _ => None,
            };
            if let Some(op) = op {
                out.push(Tok::Op(op));
                i += 2;
                continue;
            }
            out.push(Tok::Op(match ch {
                '!' => "!",
                '(' => "(",
                ')' => ")",
                ',' => ",",
                other => panic!("unexpected {other:?} in expression {src:?}"),
            }));
            i += 1;
        }
    }
    out
}

struct Eval<'a> {
    toks: Vec<Tok>,
    at: usize,
    ctx: &'a Value,
}

impl Eval<'_> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at)
    }
    fn eat(&mut self, op: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Op(o)) if *o == op) {
            self.at += 1;
            true
        } else {
            false
        }
    }
    fn or(&mut self) -> Value {
        let mut v = self.and();
        while self.eat("||") {
            let r = self.and();
            if !truthy(&v) {
                v = r;
            }
        }
        v
    }
    fn and(&mut self) -> Value {
        let mut v = self.eq();
        while self.eat("&&") {
            let r = self.eq();
            if truthy(&v) {
                v = r;
            }
        }
        v
    }
    fn eq(&mut self) -> Value {
        let mut v = self.unary();
        loop {
            if self.eat("==") {
                let r = self.unary();
                v = json!(equal(&v, &r));
            } else if self.eat("!=") {
                let r = self.unary();
                v = json!(!equal(&v, &r));
            } else {
                return v;
            }
        }
    }
    fn unary(&mut self) -> Value {
        if self.eat("!") {
            return json!(!truthy(&self.unary()));
        }
        self.primary()
    }
    fn primary(&mut self) -> Value {
        if self.eat("(") {
            let v = self.or();
            assert!(self.eat(")"), "missing ) in {:?}", self.toks);
            return v;
        }
        let tok = self.toks[self.at].clone();
        self.at += 1;
        match tok {
            Tok::Str(s) => json!(s),
            Tok::Num(n) => json!(n),
            Tok::Ident(id) if id == "true" => json!(true),
            Tok::Ident(id) if id == "false" => json!(false),
            Tok::Ident(id) if id == "null" => Value::Null,
            Tok::Ident(id) if self.peek() == Some(&Tok::Op("(")) => {
                self.at += 1;
                let mut args = Vec::new();
                if !self.eat(")") {
                    loop {
                        args.push(self.or());
                        if self.eat(")") {
                            break;
                        }
                        assert!(self.eat(","), "bad arguments to {id}");
                    }
                }
                let s = |i: usize| text(&args[i]).to_lowercase();
                match id.as_str() {
                    "startsWith" => json!(s(0).starts_with(&s(1))),
                    "endsWith" => json!(s(0).ends_with(&s(1))),
                    "contains" => json!(s(0).contains(&s(1))),
                    other => panic!("function {other} is not modelled: add it to this test"),
                }
            }
            Tok::Ident(path) => {
                let mut v = self.ctx;
                for part in path.split('.') {
                    v = v.get(part).unwrap_or(&Value::Null);
                }
                v.clone()
            }
            Tok::Op(op) => panic!("unexpected {op} in {:?}", self.toks),
        }
    }
}

/// Evaluate an expression, with or without its `${{ }}`.
fn eval(expr: &str, ctx: &Value) -> Value {
    let e = expr.trim();
    let e = e
        .strip_prefix("${{")
        .and_then(|e| e.strip_suffix("}}"))
        .unwrap_or(e);
    let mut ev = Eval {
        toks: tokens(e),
        at: 0,
        ctx,
    };
    let v = ev.or();
    assert_eq!(ev.at, ev.toks.len(), "trailing tokens in {expr:?}");
    v
}

/// Replace each `${{ … }}` in a script by its value.
fn interpolate(script: &str, ctx: &Value) -> String {
    let mut out = String::new();
    let mut rest = script;
    while let Some(i) = rest.find("${{") {
        out.push_str(&rest[..i]);
        let end = rest[i..].find("}}").expect("unclosed ${{") + i;
        out.push_str(&text(&eval(&rest[i + 3..end], ctx)));
        rest = &rest[end + 2..];
    }
    out.push_str(rest);
    out
}

// ---------------------------------------------------------------- triggers

/// A GitHub filter pattern (`v[0-9]+.[0-9]+.[0-9]+*`) as a regex.
fn filter_regex(p: &str) -> regex::Regex {
    let c: Vec<char> = p.chars().collect();
    let mut r = String::from("^");
    let mut i = 0;
    while i < c.len() {
        match c[i] {
            '*' if c.get(i + 1) == Some(&'*') => {
                r.push_str(".*");
                i += 1;
            }
            '*' => r.push_str("[^/]*"),
            '+' | '?' => r.push(c[i]),
            '[' => {
                let end = c[i..].iter().position(|&x| x == ']').unwrap() + i;
                r.extend(&c[i..=end]);
                i = end;
            }
            ch => r.push_str(&regex::escape(&ch.to_string())),
        }
        i += 1;
    }
    r.push('$');
    regex::Regex::new(&r).unwrap()
}

fn strings(y: &Yaml) -> Vec<String> {
    match y {
        Yaml::Array(a) => a
            .iter()
            .filter_map(|x| x.as_str().map(String::from))
            .collect(),
        Yaml::String(s) => vec![s.clone()],
        _ => Vec::new(),
    }
}

/// One event GitHub sends, and what the story knows about it.
#[derive(Clone)]
struct Event {
    name: &'static str,
    github: Value,
    /// `workflow_run` only: the upstream run was started by a tag push.
    upstream_tag: bool,
}

/// Whether `on:` starts the workflow for this event.
fn starts(on: &Yaml, e: &Event) -> bool {
    let t = &on[e.name];
    if t.is_badvalue() {
        return false;
    }
    let types_ok = |action: &str| {
        let ty = strings(&t["types"]);
        ty.is_empty() || ty.iter().any(|x| x == action)
    };
    match e.name {
        "push" => {
            let r = e.github["ref"].as_str().unwrap();
            if let Some(tag) = r.strip_prefix("refs/tags/") {
                strings(&t["tags"])
                    .iter()
                    .any(|p| filter_regex(p).is_match(tag))
            } else {
                let branch = r.strip_prefix("refs/heads/").unwrap();
                strings(&t["branches"])
                    .iter()
                    .any(|p| filter_regex(p).is_match(branch))
            }
        }
        "workflow_run" => {
            let run = &e.github["event"]["workflow_run"];
            let named = strings(&t["workflows"])
                .iter()
                .any(|w| Some(w.as_str()) == run["name"].as_str());
            let filtered = !t["branches"].is_badvalue() || !t["branches-ignore"].is_badvalue();
            // 2efd6f7: a branch filter never matches a run a tag push started.
            let branch_ok = if !filtered {
                true
            } else if e.upstream_tag {
                false
            } else {
                let b = run["head_branch"].as_str().unwrap_or_default();
                strings(&t["branches"])
                    .iter()
                    .any(|p| filter_regex(p).is_match(b))
            };
            named && types_ok("completed") && branch_ok
        }
        "release" => types_ok(e.github["event"]["action"].as_str().unwrap_or_default()),
        _ => true,
    }
}

// ---------------------------------------------------------------- jobs

/// What ran in one workflow run: (job, registry) for each publish step that ran.
fn run_workflow(doc: &Yaml, e: &Event) -> Vec<(String, &'static str)> {
    let mut published = Vec::new();
    let Some(jobs) = doc["jobs"].as_hash() else {
        return published;
    };
    for (job_name, job) in jobs {
        let job_name = job_name.as_str().unwrap().to_string();
        let mut ctx = json!({"github": e.github, "steps": {}, "secrets": {}, "env": {}});
        if let Some(cond) = job["if"].as_str()
            && !truthy(&eval(cond, &ctx))
        {
            continue;
        }
        for step in job["steps"].as_vec().into_iter().flatten() {
            if let Some(cond) = step["if"].as_str()
                && !truthy(&eval(cond, &ctx))
            {
                continue;
            }
            let Some(script) = step["run"].as_str() else {
                continue; // an action (`uses:`): checkout, setup, auth
            };
            for (needle, registry) in [
                ("cargo publish", "crates.io"),
                ("npm publish", "npm"),
                ("git -C tap push", "homebrew"),
            ] {
                if script.contains(needle) {
                    published.push((job_name.clone(), registry));
                }
            }
            // Only steps whose outputs a later `if` reads are run.
            let Some(id) = step["id"].as_str() else {
                continue;
            };
            let outputs = run_bash(&interpolate(script, &ctx));
            ctx["steps"][id] = json!({"outputs": outputs});
        }
    }
    published
}

/// Run a step's script as GitHub's `bash` shell does; return what it wrote to
/// `$GITHUB_OUTPUT`.
fn run_bash(script: &str) -> Map<String, Value> {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("output");
    let file = dir.path().join("step.sh");
    std::fs::write(&out, "").unwrap();
    std::fs::write(&file, script).unwrap();
    let status = std::process::Command::new("bash")
        .args(["--noprofile", "--norc", "-eo", "pipefail"])
        .arg(&file)
        .env("GITHUB_OUTPUT", &out)
        .stdout(std::process::Stdio::null())
        .status()
        .expect("bash");
    assert!(status.success(), "step failed:\n{script}");
    std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .filter_map(|l| l.split_once('='))
        .map(|(k, v)| (k.to_string(), json!(v)))
        .collect()
}

// ---------------------------------------------------------------- stories

fn tag_push(tag: &str) -> Event {
    Event {
        name: "push",
        github: json!({
            "event_name": "push", "ref": format!("refs/tags/{tag}"), "ref_name": tag,
            "event": {}
        }),
        upstream_tag: false,
    }
}

/// Release finished; `upstream` is the event that started it.
fn release_run_done(upstream: &str, branch: &str, conclusion: &str) -> Event {
    Event {
        name: "workflow_run",
        github: json!({
            "event_name": "workflow_run", "ref": "refs/heads/main", "ref_name": "main",
            "event": {"action": "completed", "workflow_run": {
                "name": "Release", "event": upstream, "conclusion": conclusion,
                "head_branch": branch,
            }}
        }),
        upstream_tag: upstream == "push",
    }
}

fn pull_request(branch: &str) -> Vec<Event> {
    vec![
        Event {
            name: "pull_request",
            github: json!({
                "event_name": "pull_request", "ref": "refs/pull/1/merge",
                "ref_name": "1/merge", "head_ref": branch, "event": {}
            }),
            upstream_tag: false,
        },
        release_run_done("pull_request", branch, "success"),
    ]
}

fn release_by_hand(tag: &str, prerelease: bool) -> Event {
    Event {
        name: "release",
        github: json!({
            "event_name": "release", "ref": format!("refs/tags/{tag}"), "ref_name": tag,
            "event": {"action": "published", "release": {"tag_name": tag, "prerelease": prerelease}}
        }),
        upstream_tag: false,
    }
}

fn dispatch(tag: &str) -> Event {
    Event {
        name: "workflow_dispatch",
        github: json!({
            "event_name": "workflow_dispatch", "ref": "refs/heads/main", "ref_name": "main",
            "event": {"inputs": {"tag": tag}}
        }),
        upstream_tag: false,
    }
}

/// (story, its events, how many times crates.io and npm must be published)
fn stories() -> Vec<(&'static str, Vec<Event>, usize, usize)> {
    vec![
        // a20908b: Release creates the release with GITHUB_TOKEN: no `release` event.
        (
            "a tag release (v2.6.0)",
            vec![
                tag_push("v2.6.0"),
                release_run_done("push", "v2.6.0", "success"),
            ],
            1,
            1,
        ),
        (
            "a prerelease tag (v2.6.0-beta.1)",
            vec![
                tag_push("v2.6.0-beta.1"),
                release_run_done("push", "v2.6.0-beta.1", "success"),
            ],
            0,
            0,
        ),
        (
            "a tag whose Release run failed (v2.6.1)",
            vec![
                tag_push("v2.6.1"),
                release_run_done("push", "v2.6.1", "failure"),
            ],
            1,
            0,
        ),
        // 3b416fe: the branch read as a prerelease tag; one with no `-x` would not.
        (
            "a pull request from docs/2.4.0-readme",
            pull_request("docs/2.4.0-readme"),
            0,
            0,
        ),
        (
            "a pull request from perf/index",
            pull_request("perf/index"),
            0,
            0,
        ),
        (
            "a push to main",
            vec![Event {
                name: "push",
                github: json!({
                    "event_name": "push", "ref": "refs/heads/main", "ref_name": "main",
                    "event": {}
                }),
                upstream_tag: false,
            }],
            0,
            0,
        ),
        ("a dispatch for v2.5.0", vec![dispatch("v2.5.0")], 1, 1),
        (
            "a release made by hand (v2.6.0)",
            vec![release_by_hand("v2.6.0", false)],
            1,
            1,
        ),
        (
            "a prerelease made by hand (v2.6.0-rc.1)",
            vec![release_by_hand("v2.6.0-rc.1", true)],
            0,
            0,
        ),
    ]
}

/// Every way the workflow text publishes wrongly, in words.
fn problems(publish_yml: &str) -> Vec<String> {
    let doc = &YamlLoader::load_from_str(publish_yml).unwrap()[0];
    let mut out = Vec::new();
    for (story, events, want_crates, want_npm) in stories() {
        let mut ran: BTreeMap<&str, Vec<String>> = BTreeMap::new();
        for e in &events {
            if !starts(&doc["on"], e) {
                continue;
            }
            for (job, registry) in run_workflow(doc, e) {
                // 808b821: crates.io refuses a token minted for workflow_run.
                if registry == "crates.io" && e.name == "workflow_run" {
                    out.push(format!(
                        "{story}: job {job} runs `cargo publish` on workflow_run, and \
                         crates.io Trusted Publishing refuses that event's token"
                    ));
                }
                ran.entry(registry)
                    .or_default()
                    .push(format!("{job} on {}", e.name));
            }
        }
        // The tap takes the same release asset path as npm.
        for (registry, want) in [
            ("crates.io", want_crates),
            ("npm", want_npm),
            ("homebrew", want_npm),
        ] {
            let got = ran.get(registry).cloned().unwrap_or_default();
            if got.len() != want {
                out.push(format!(
                    "{story}: {registry} is published {} times, want {want} ({got:?})",
                    got.len()
                ));
            }
        }
    }
    out
}

#[test]
fn the_publish_workflow_publishes_once_per_release_and_never_for_a_pull_request() {
    let p = problems(&read(PUBLISH));
    assert!(p.is_empty(), "{PUBLISH}:\n{}", p.join("\n"));
}

/// The tag release story has no `release` event because Release creates the release with
/// GITHUB_TOKEN (a20908b). A personal token there would also fire `release` and publish
/// twice; change the story first.
#[test]
fn the_release_workflow_creates_the_release_with_github_token() {
    let doc = &YamlLoader::load_from_str(&read(RELEASE)).unwrap()[0];
    let host = &doc["jobs"]["host"];
    assert_eq!(
        host["env"]["GH_TOKEN"].as_str(),
        Some("${{ secrets.GITHUB_TOKEN }}"),
        "{RELEASE}: the host job (which runs `gh release create`) must use GITHUB_TOKEN"
    );
    let creates = host["steps"]
        .as_vec()
        .unwrap()
        .iter()
        .filter(|s| {
            s["run"]
                .as_str()
                .is_some_and(|r| r.contains("gh release create"))
        })
        .count();
    assert_eq!(
        creates, 1,
        "{RELEASE}: one `gh release create` step, in host"
    );
}

/// Each publish bug fixed before, put back into today's workflow, fails the test.
#[test]
fn each_past_publish_bug_is_caught() {
    let yml = read(PUBLISH);
    let put_back_in = |jobs: usize, from: &str, to: &str| -> String {
        assert_eq!(
            yml.matches(from).count(),
            jobs,
            "{PUBLISH} changed: update this mutation ({from:?})"
        );
        yml.replace(from, to)
    };
    let put_back = |from: &str, to: &str| put_back_in(1, from, to);
    let bugs = [
        (
            "3b416fe: the npm and Homebrew jobs run after a pull request's Release run",
            put_back_in(
                2,
                "&&\n        github.event.workflow_run.event == 'push')",
                ")",
            ),
        ),
        (
            "3b416fe: a prerelease tag skips only its own step",
            put_back(
                "      - name: Publish to NPM\n        if: steps.get_tag.outputs.skip != 'true'\n",
                "      - name: Publish to NPM\n",
            ),
        ),
        (
            "808b821: crates.io publishes on workflow_run",
            put_back(
                "(github.event_name == 'push' && startsWith(github.ref, 'refs/tags/')) ||",
                "(github.event_name == 'push' && startsWith(github.ref, 'refs/tags/')) ||\n      github.event_name == 'workflow_run' ||",
            ),
        ),
        (
            "a20908b: no workflow_run trigger (only `release`, which never fires)",
            put_back(
                "  workflow_run:\n    workflows: [\"Release\"]\n    types: [completed]\n",
                "",
            ),
        ),
        (
            "2efd6f7: a branches filter on workflow_run",
            put_back(
                "    types: [completed]\n",
                "    types: [completed]\n    branches: ['v*']\n",
            ),
        ),
    ];
    for (bug, text) in bugs {
        let p = problems(&text);
        assert!(!p.is_empty(), "the test does not catch {bug}");
        eprintln!("{bug}:\n  {}", p.join("\n  "));
    }
}

#[test]
fn expressions_follow_github_rules() {
    let ctx =
        json!({"github": {"event_name": "Push", "event": {"release": {"prerelease": false}}}});
    assert_eq!(eval("github.event_name == 'push'", &ctx), json!(true));
    assert_eq!(eval("!github.event.release.prerelease", &ctx), json!(true));
    assert_eq!(eval("github.nothing.here", &ctx), Value::Null);
    assert_eq!(eval("'a' && 'b'", &ctx), json!("b"));
    assert_eq!(eval("'' || 'b'", &ctx), json!("b"));
    assert_eq!(
        eval("startsWith('refs/tags/v1', 'refs/tags/')", &ctx),
        json!(true)
    );
    assert_eq!(eval("${{ 'it''s' }}", &ctx), json!("it's"));
    assert!(filter_regex("v[0-9]+.[0-9]+.[0-9]+*").is_match("v2.6.0-beta.1"));
    assert!(!filter_regex("v[0-9]+.[0-9]+.[0-9]+*").is_match("main"));
    assert!(filter_regex("**[0-9]+.[0-9]+.[0-9]+*").is_match("releases/v1.0.0"));
}
