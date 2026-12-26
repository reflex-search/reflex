//! The Claude Code hooks this repository runs on its own agents (`.claude/settings.json`):
//! `scripts/agent-check.sh` (clippy and tests before an agent ends its turn),
//! `scripts/wait-guard.py` (refuses waits that can hang) and the helper it points
//! to, `scripts/wait-for.sh`, and its CI condition, `scripts/ci-done.py`. The commands below
//! are from real sessions.
#![cfg(unix)]

use serde_json::{Value, json};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn settings_run_the_scripts() {
    use std::os::unix::fs::PermissionsExt;

    let text = std::fs::read_to_string(root().join(".claude/settings.json")).unwrap();
    let settings: Value = serde_json::from_str(&text).unwrap();
    let hooks = &settings["hooks"];
    let command = |event: &str| -> (String, String) {
        let entry = &hooks[event][0];
        let matcher = entry["matcher"].as_str().unwrap_or("").to_string();
        let command = entry["hooks"][0]["command"]
            .as_str()
            .unwrap_or_else(|| panic!("{event}"));
        (matcher, command.to_string())
    };
    assert_eq!(
        command("PreToolUse"),
        (
            "Bash|Monitor".into(),
            "\"$CLAUDE_PROJECT_DIR\"/scripts/wait-guard.py".into()
        )
    );
    for event in ["Stop", "SubagentStop"] {
        assert_eq!(
            command(event).1,
            "\"$CLAUDE_PROJECT_DIR\"/scripts/agent-check.sh",
            "{event}"
        );
    }
    for script in [
        "wait-guard.py",
        "agent-check.sh",
        "wait-for.sh",
        "ci-done.py",
    ] {
        let mode = std::fs::metadata(root().join("scripts").join(script))
            .unwrap()
            .permissions()
            .mode();
        assert!(mode & 0o111 != 0, "scripts/{script} must be executable");
    }
}

/// Runs the guard on one tool call: (exit code, stderr).
fn guard(tool: &str, background: bool, command: &str, env: &[(&str, &str)]) -> (i32, String) {
    let input = json!({
        "hook_event_name": "PreToolUse",
        "tool_name": tool,
        "tool_input": { "command": command, "run_in_background": background },
    });
    raw_guard(&input.to_string(), env)
}

fn raw_guard(input: &str, env: &[(&str, &str)]) -> (i32, String) {
    let mut child = Command::new(root().join("scripts/wait-guard.py"))
        .envs(env.iter().copied())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run scripts/wait-guard.py (needs python3)");
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// (tool, run_in_background, command, a phrase of the refusal).
const REFUSED: &[(&str, bool, &str, &str)] = &[
    // 2026-11-27: one of 9 loops that hung about 16 hours.
    (
        "Bash",
        true,
        "until command grep -q ALLDONE gates.log; do sleep 20; done",
        "no deadline",
    ),
    // 2026-10-28: never ended; pgrep -f matched the loop's own shell.
    (
        "Bash",
        true,
        r#"while pgrep -f "session_bench.py run" >/dev/null; do sleep 10; done; tail -12 bench.log"#,
        "matches this",
    ),
    (
        "Bash",
        false,
        r#"pgrep -f "session_bench.py run" >/dev/null && echo RUNNING || echo DONE"#,
        "matches this",
    ),
    // pkill kills its own shell: the commands after it never ran.
    (
        "Bash",
        false,
        r#"pkill -f "impact_keys.py tokio 24" ; sleep 1; python3 impact_keys.py"#,
        "matches this",
    ),
    (
        "Bash",
        false,
        r#"pkill -INT -f "release/rfx refs ensureAttributes""#,
        "matches this",
    ),
    // Bounded, but never ends early: pgrep always finds the shell.
    (
        "Bash",
        false,
        r#"for i in $(seq 1 118); do pgrep -f "session_bench.py run" >/dev/null || break; sleep 5; done"#,
        "matches this",
    ),
    (
        "Bash",
        false,
        r#"ps aux | grep -c "cargo check""#,
        "matches this",
    ),
    (
        "Bash",
        false,
        r#"ps -eo pid,args | grep -E 'cargo|rustc'"#,
        "matches this",
    ),
    (
        "Monitor",
        false,
        r#"until [ "$(pgrep -f 'session_bench.py run' | wc -l)" -eq 0 ]; do sleep 30; done; echo done"#,
        "matches this",
    ),
    // Detached from a foreground command: no tool timeout ends it.
    (
        "Bash",
        false,
        "( until [ -f done.flag ]; do sleep 10; done; echo ok ) &",
        "no deadline",
    ),
    (
        "Bash",
        true,
        "until command grep -q 'exited with code' /scratch/x/tasks/b1uufsqy8.output; do sleep 15; done",
        "tells you when it exits",
    ),
];

/// (tool, run_in_background, command).
const ALLOWED: &[(&str, bool, &str)] = &[
    (
        "Bash",
        true,
        "timeout 120 bash -c 'until grep -q PROBE run.log; do sleep 1; done'; head -5 run.log",
    ),
    (
        "Bash",
        true,
        "scripts/wait-for.sh 30m -- grep -qE '^done|Traceback' run.log",
    ),
    (
        "Bash",
        true,
        "scripts/wait-for.sh 1h --gone 'session_bench.py run'",
    ),
    (
        "Bash",
        true,
        "end=$((SECONDS + 600)); until grep -q done run.log || [ $SECONDS -ge $end ]; do sleep 5; done",
    ),
    // In the foreground, the Bash tool's timeout is the deadline.
    (
        "Bash",
        false,
        "until grep -q done run.log; do sleep 1; done",
    ),
    (
        "Bash",
        false,
        r#"pgrep -f "[s]ession_bench.py run" >/dev/null && echo RUNNING"#,
    ),
    (
        "Bash",
        false,
        r#"pgrep -af "session_bench.py run" | grep -v pgrep | wc -l"#,
    ),
    ("Bash", false, r#"ps aux | grep "[s]ession_bench.py run""#),
    ("Bash", false, "ps aux | grep session_bench | grep -v grep"),
    // A regex is tested as a regex: `cargo (check|build)` does not match its own text.
    (
        "Bash",
        false,
        r#"ps -eo pid,args | grep -E 'cargo (check|build)'"#,
    ),
    ("Bash", false, "pgrep -x cargo; pgrep -x rustc"),
    (
        "Bash",
        true,
        "sleep 30; timeout 3600 gh pr checks 80 --watch --interval 60",
    ),
    ("Bash", true, "cargo test 2>&1 | tail -5"),
    (
        "Monitor",
        false,
        "tail -f run.log | grep --line-buffered -E 'done|FAILED|Traceback'",
    ),
    ("Read", false, r#"pgrep -f "session_bench.py run""#),
];

#[test]
fn wait_guard_refuses_waits_that_can_hang() {
    for (tool, background, command, phrase) in REFUSED {
        let (code, stderr) = guard(tool, *background, command, &[]);
        assert_eq!(
            code, 2,
            "should refuse ({tool}, background {background}): {command}\n{stderr}"
        );
        assert!(stderr.contains(phrase), "{command}\n{stderr}");
    }
}

#[test]
fn wait_guard_allows_waits_with_a_deadline() {
    for (tool, background, command) in ALLOWED {
        let (code, stderr) = guard(tool, *background, command, &[]);
        assert_eq!(
            code, 0,
            "should allow ({tool}, background {background}): {command}\n{stderr}"
        );
    }
}

#[test]
fn wait_guard_fix_is_accepted() {
    // The refusal names a bracketed pattern; the same command with it passes.
    let command = r#"pgrep -f "session_bench.py run" >/dev/null && echo RUNNING"#;
    let (_, stderr) = guard("Bash", false, command, &[]);
    let fix = stderr
        .split("Bracket one character: '")
        .nth(1)
        .and_then(|s| s.split('\'').next())
        .unwrap_or_else(|| panic!("no bracketed pattern in:\n{stderr}"));
    assert_eq!(fix, "[s]ession_bench.py run");
    let fixed = command.replace("session_bench.py run", fix);
    assert_eq!(guard("Bash", false, &fixed, &[]).0, 0, "{fixed}");
}

#[test]
fn wait_guard_stays_out_of_the_way() {
    let hang = "until grep -q ALLDONE gates.log; do sleep 20; done";
    assert_eq!(
        guard("Bash", true, hang, &[("REFLEX_WAIT_GUARD", "0")]).0,
        0
    );
    assert_eq!(raw_guard("not json", &[]).0, 0);
    assert_eq!(
        raw_guard(r#"{"tool_name":"Bash","tool_input":{}}"#, &[]).0,
        0
    );
}

/// Runs `sh -c SCRIPT` (from the repository root): (exit code, stdout, seconds).
/// The shell's command line holds the script, as the Bash tool's shell does.
fn sh(script: &str) -> (i32, String, f64) {
    let start = Instant::now();
    let out = Command::new("sh")
        .arg("-c")
        .arg(script)
        .current_dir(root())
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr),
        start.elapsed().as_secs_f64(),
    )
}

#[test]
fn wait_for_gives_up_at_the_deadline() {
    let (code, out, secs) = sh("scripts/wait-for.sh 2 --every 1 -- false");
    assert_eq!(code, 124, "{out}");
    assert!(out.contains("gave up at the deadline (2): false"), "{out}");
    assert!((2.0..10.0).contains(&secs), "{secs} s");
}

/// `$SECONDS` counts whole seconds: a wait that starts late in one second and checks
/// early in the next saw 1 s pass after a few milliseconds, and gave up 1 s early
/// (macOS CI, 2026-12-10: a 2 s deadline after 1.15 s). Start 0.8 s into a second,
/// with a condition that takes 0.3 s, so the first check ends in the next second.
#[test]
fn wait_for_never_gives_up_before_the_deadline() {
    use std::time::{SystemTime, UNIX_EPOCH};
    let sub_ms = || {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .subsec_millis()
    };
    let deadline = Instant::now() + Duration::from_secs(5);
    while !(800..850).contains(&sub_ms()) {
        assert!(
            Instant::now() < deadline,
            "the clock never reached 0.8 s into a second"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let (code, out, secs) = sh("scripts/wait-for.sh 2 --every 1 -- sh -c 'sleep 0.3; false'");
    assert_eq!(code, 124, "{out}");
    assert!(
        (2.0..10.0).contains(&secs),
        "gave up after {secs} s, before the 2 s deadline"
    );
}

#[test]
fn wait_for_ends_when_the_condition_holds() {
    let (code, out, secs) = sh("scripts/wait-for.sh 5 --every 1 -- sh -c 'test -d scripts'");
    assert_eq!(code, 0, "{out}");
    // `$SECONDS` counts whole seconds of the clock: a first check that crosses a second
    // boundary prints 1 s (macOS CI, 2026-12-13). Under 1 s of wall time means no
    // `--every 1` pause ran, so the first check ended the wait.
    assert!(
        out.contains("wait-for: done after 0 s") || out.contains("wait-for: done after 1 s"),
        "{out}"
    );
    assert!(
        secs < 1.0,
        "took {secs} s: the wait did not end at the first check"
    );
}

/// The answer is in the output of the run that succeeds: `scripts/ci-done.py` says
/// GREEN or FAILED there (#134: the wait hid it, so it ended the same both ways).
/// The runs that fail stay hidden.
#[test]
fn wait_for_prints_the_output_of_the_run_that_succeeds() {
    let (code, out, _) = sh("f=$(mktemp); scripts/wait-for.sh 10 --every 1 -- \
         sh -c 'if [ -s '$f' ]; then echo GREEN; else echo not yet; echo x > '$f'; false; fi'; \
         c=$?; rm -f $f; exit $c");
    assert_eq!(code, 0, "{out}");
    assert!(out.starts_with("GREEN\nwait-for: done after"), "{out}");
    assert!(!out.lines().any(|l| l == "not yet"), "{out}");
}

#[test]
fn wait_for_pid_ends_with_the_process() {
    let mut child = Command::new("sleep").arg("1").spawn().unwrap();
    let pid = child.id();
    let reaper = std::thread::spawn(move || child.wait());
    let (code, out, secs) = sh(&format!("scripts/wait-for.sh 20 --every 1 --pid {pid}"));
    assert_eq!(code, 0, "{out}");
    assert!(secs < 10.0, "{secs} s: {out}");
    reaper.join().unwrap().unwrap();
}

#[test]
fn wait_for_gone_leaves_out_its_own_shell() {
    // The shell running the wait holds the pattern (`; true` keeps that shell alive):
    // a plain `pgrep -f` loop would never end here.
    let (code, out, secs) =
        sh("scripts/wait-for.sh 20 --every 1 --gone 'zzqq_own_shell_marker'; true");
    assert_eq!(code, 0, "{out}");
    assert!(out.contains("wait-for: done after"), "{out}");
    assert!(secs < 10.0, "{secs} s: {out}");
}

#[test]
fn wait_for_gone_waits_for_other_processes() {
    let mut other = Command::new("sh")
        .arg("-c")
        .arg("sleep 2; : zzqq_other_marker")
        .spawn()
        .unwrap();
    std::thread::sleep(Duration::from_millis(200));
    let reaper = std::thread::spawn(move || other.wait());
    let (code, out, secs) = sh("scripts/wait-for.sh 20 --every 1 --gone 'zzqq_other_marker'");
    assert_eq!(code, 0, "{out}");
    assert!(
        secs >= 1.0,
        "returned while the other process ran: {secs} s: {out}"
    );
    assert!(secs < 10.0, "{secs} s: {out}");
    reaper.join().unwrap().unwrap();
}

#[test]
fn wait_for_refuses_a_bad_call() {
    for args in [
        "5",
        "1x -- true",
        "1m5s -- true",
        "5 --pid abc",
        "5 --every 0 -- true",
        "5 --what x",
    ] {
        let (code, out, _) = sh(&format!("scripts/wait-for.sh {args}"));
        assert_eq!(code, 2, "{args}: {out}");
        assert!(out.contains("DEADLINE"), "{args}: {out}");
    }
}

/// A `gh` that answers the 3 REST requests of `scripts/ci-done.py` from `dir`: the
/// pull request, its check runs and its commit statuses. With `error`, it fails.
fn fake_gh(dir: &Path, pull: &Value, runs: &[Value], statuses: &[Value], error: &str) {
    let write = |name: &str, text: String| std::fs::write(dir.join(name), text).unwrap();
    write("pull", pull.to_string());
    write(
        "runs",
        json!({"total_count": runs.len(), "check_runs": runs}).to_string(),
    );
    write("statuses", json!({"statuses": statuses}).to_string());
    write("error", error.to_string());
    executable(
        &dir.join("gh"),
        r#"#!/bin/sh
d=$(dirname "$0")
[ "$1" = api ] || { echo "GraphQL is refused here (HTTP 403)" >&2; exit 1; }
[ -s "$d/error" ] && { cat "$d/error" >&2; exit 1; }
case $2 in
*/pulls/7) cat "$d/pull" ;;
*/check-runs?per_page=100) cat "$d/runs" ;;
*/status?per_page=100) cat "$d/statuses" ;;
*) echo "gh: Not Found (HTTP 404)" >&2; exit 1 ;;
esac
"#,
    );
}

fn executable(path: &Path, text: &str) {
    use std::os::unix::fs::PermissionsExt;
    std::fs::write(path, text).unwrap();
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
}

/// A script of `scripts/`, run in `cwd` with the programs of `dir` first in `PATH`:
/// (exit code, stdout, stderr).
fn with_programs(dir: &Path, cwd: &Path, script: &str, args: &[&str]) -> (i32, String, String) {
    let out = Command::new("sh")
        .args(["-c", r#"PATH="$0:$PATH" exec "$@""#])
        .arg(dir)
        .arg(root().join("scripts").join(script))
        .args(args)
        .env_remove("REFLEX_AGENT_CHECK")
        .stdin(Stdio::null())
        .current_dir(cwd)
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).trim().to_string(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn ci_done(dir: &Path, args: &[&str]) -> (i32, String, String) {
    with_programs(dir, &root(), "ci-done.py", args)
}

fn run(name: &str, status: &str, conclusion: Value) -> Value {
    json!({"name": name, "status": status, "conclusion": conclusion})
}

const HEAD: &str = "60d9215894ac21f9d5ba1ceab3bdf2663298d434";

fn pull(state: &str, mergeable: Value) -> Value {
    json!({"state": state, "merged": state == "closed", "mergeable": mergeable,
           "head": {"sha": HEAD}})
}

const REQUIRED: [&str; 3] = [
    "Test (ubuntu-latest)",
    "Test (windows-latest)",
    "Test (macos-15-intel)",
];

fn all_green() -> Vec<Value> {
    REQUIRED
        .iter()
        .map(|n| run(n, "completed", json!("success")))
        .collect()
}

/// Each case is a wait that went wrong once (`.context/ORGANIC_ARCHITECTURE_RESEARCH.md`,
/// class G): #122 merged with macOS queued, its rerun job out of the check list; #103
/// and #132 conflicted with `main`, so no CI ran and a wait for runs waited on nothing.
#[test]
fn ci_done_answers_only_when_every_required_job_is_done() {
    let (code, out, _) = sh("scripts/ci-done.py --required");
    assert_eq!(code, 0, "{out}");
    assert_eq!(
        out.lines().collect::<Vec<_>>(),
        REQUIRED,
        "the Test jobs of .github/workflows/ci.yml"
    );
    let open = pull("open", json!(true));
    let mut skipped = all_green();
    skipped.push(run(
        "cargo release (dry run)",
        "completed",
        json!("skipped"),
    ));
    let mut rerun = all_green();
    rerun.pop(); // the macOS rerun: out of the list for a while
    let mut queued = all_green();
    queued[2] = run("Test (macos-15-intel)", "queued", Value::Null);
    let mut no_runner = all_green();
    no_runner[2] = run("Test (macos-15-intel)", "completed", json!("cancelled"));
    let status = |state: &str| vec![json!({"context": "ext", "state": state})];

    // `Ok`: the line on stdout, exit 0. `Err`: not yet, why on stderr, exit 1.
    type Case<'a> = (
        &'a str,
        &'a str,
        Value,
        Vec<Value>,
        Vec<Value>,
        Result<&'a str, &'a str>,
    );
    #[rustfmt::skip]
    let cases: Vec<Case> = vec![
        ("all green", "60d9215", open.clone(), all_green(), vec![], Ok("GREEN")),
        ("a skipped job", "60d9215", open.clone(), skipped, vec![], Ok("GREEN")),
        ("a good status", "60d9215", open.clone(), all_green(), status("success"), Ok("GREEN")),
        ("old head", "f14f64c", open.clone(), all_green(), vec![], Err("the head is")),
        ("conflict", "60d9215", pull("open", json!(false)), vec![], vec![], Ok("CONFLICTING")),
        ("rerun out of the list", "60d9215", open.clone(), rerun, vec![],
            Err("not listed: Test (macos-15-intel)")),
        ("queued", "60d9215", open.clone(), queued, vec![], Err("running: Test (macos-15-intel)")),
        ("no runner", "60d9215", open.clone(), no_runner, vec![],
            Ok("FAILED Test (macos-15-intel) (CANCELLED)")),
        ("a failed status", "60d9215", open.clone(), all_green(), status("failure"),
            Ok("FAILED ext (FAILURE)")),
        ("a pending status", "60d9215", open, all_green(), status("pending"),
            Err("running: ext")),
        ("mergeable not known yet", "60d9215", pull("open", Value::Null), all_green(), vec![],
            Err("mergeable")),
    ];
    for (case, sha, pull, runs, statuses, want) in cases {
        let dir = tempfile::tempdir().unwrap();
        fake_gh(dir.path(), &pull, &runs, &statuses, "");
        let (code, out, err) = ci_done(dir.path(), &["7", sha]);
        match want {
            Ok(line) => assert_eq!((code, out.as_str()), (0, line), "{case}: {err}"),
            Err(why) => assert!(
                code == 1 && out.is_empty() && err.contains(why),
                "{case}: {code} {out} {err}"
            ),
        }
    }
}

/// An error that no later run can clear ends the wait with `ERROR` (class I): a cloud
/// session refused `gh pr view`, and the script said "not yet" until the deadline. One
/// that can pass is "not yet".
#[test]
fn ci_done_ends_the_wait_on_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let gh = |state: &str, error: &str| {
        fake_gh(
            dir.path(),
            &pull(state, json!(true)),
            &all_green(),
            &[],
            error,
        )
    };
    let ends = |args: &[&str], why: &str| {
        let (code, out, err) = ci_done(dir.path(), args);
        assert!(
            code == 0 && out.starts_with("ERROR ") && out.contains(why),
            "{args:?}: {code} {out} {err}"
        );
    };
    gh("open", "");
    ends(&["7"], "usage");
    ends(&["7", "60d9"], "no commit id");
    ends(&["8", "60d9215"], "HTTP 404");
    gh("closed", "");
    ends(&["7", "60d9215"], "is merged");
    gh("open", "gh: Resource not accessible (HTTP 403)");
    ends(&["7", "60d9215"], "HTTP 403");
    gh(
        "open",
        "To get started with GitHub CLI, please run:  gh auth login",
    );
    ends(&["7", "60d9215"], "gh auth login");

    // Through the wait: it ends at the first check, and the reason is in its output.
    let wait = [
        "20",
        "--every",
        "10",
        "--",
        "scripts/ci-done.py",
        "7",
        "60d9215",
    ];
    let (code, out, _) = with_programs(dir.path(), &root(), "wait-for.sh", &wait);
    assert_eq!(code, 0, "{out}");
    assert!(
        out.starts_with("ERROR ") && out.contains("done after"),
        "{out}"
    );

    for error in [
        "gh: Bad Gateway (HTTP 502)",
        "gh: API rate limit exceeded (HTTP 403)",
        "error connecting to api.github.com",
    ] {
        gh("open", error);
        let (code, out, err) = ci_done(dir.path(), &["7", "60d9215"]);
        assert!(
            code == 1 && out.is_empty() && err.contains(error),
            "{error}: {code} {out} {err}"
        );
    }
}

/// `scripts/agent-check.sh` with a `cargo` that fails while the file `broken` is there.
/// Each exit 0 says what it is: silence on a failure already reported was read as a
/// pass (class I).
#[test]
fn agent_check_says_what_each_exit_0_is() {
    let bin = tempfile::tempdir().unwrap();
    executable(
        &bin.path().join("cargo"),
        "#!/bin/sh\n[ ! -e broken ] || { echo 'error: it is broken'; exit 1; }\n",
    );
    let tree = tempfile::tempdir().unwrap();
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .args(["-c", "user.name=t", "-c", "user.email=t@example.com"])
            .args(args)
            .current_dir(tree.path())
            .output()
            .unwrap();
        assert!(out.status.success(), "git {args:?}: {out:?}");
    };
    let says = |step: &str, want_code: i32, want: &str| {
        let (code, out, err) = with_programs(bin.path(), tree.path(), "agent-check.sh", &[]);
        assert_eq!(code, want_code, "{step}: {out} {err}");
        let text = if code == 0 { &out } else { &err };
        assert!(text.contains(want), "{step}: {out} {err}");
        out
    };

    says("no repository", 0, "not run: not a git repository");
    git(&["init", "-q"]);
    git(&["commit", "-q", "--allow-empty", "-m", "base"]);
    says("no change", 0, "not run: no uncommitted change");
    std::fs::write(tree.path().join("a.rs"), "fn a() {}\n").unwrap();
    says("a change", 0, "agent check: passed");
    says("the same change", 0, "passed before on these same changes");

    std::fs::write(tree.path().join("broken"), "").unwrap();
    says("a failure", 2, "it is broken");
    let out = says("the same failure", 0, "NOT passed");
    let shown: Value = serde_json::from_str(&out).expect("one JSON object for the hook");
    let message = shown["systemMessage"].as_str().unwrap();
    assert!(message.contains("cargo clippy --all-targets"), "{message}");

    std::fs::remove_file(tree.path().join("broken")).unwrap();
    std::fs::write(tree.path().join("a.rs"), "fn b() {}\n").unwrap();
    says("fixed", 0, "agent check: passed");
}

/// Each tracked text file is checked out with LF on every OS. `\r\n` broke a test on
/// Windows three times (`b87e3a4`, `cbe2d9a`, `ece53c7`), and each fix was for one file.
#[test]
fn every_text_file_is_checked_out_with_lf() {
    let out = Command::new("git")
        .current_dir(root())
        .args(["ls-files", "--eol"])
        .output()
        .unwrap();
    let out = String::from_utf8(out.stdout).unwrap();
    // `i/lf w/lf attr/text=auto eol=lf <tab> path`; `i/-text` is a binary file.
    let wrong: Vec<&str> = out
        .lines()
        .filter(|l| !l.starts_with("i/-text"))
        .filter(|l| !l.split('\t').next().unwrap().trim_end().ends_with("eol=lf"))
        .collect();
    assert!(out.lines().count() > 500, "git ls-files --eol gave {out:?}");
    assert!(wrong.is_empty(), "no eol=lf:\n{}", wrong.join("\n"));
}

/// CI and the releases use the Rust that rust-toolchain.toml names. `stable` there or a
/// toolchain step in a workflow brings a new Rust's lints into an unrelated pull request
/// (#154). `next-rust.yml` is the one place that tries another.
#[test]
fn every_workflow_uses_the_pinned_rust() {
    let pin = std::fs::read_to_string(root().join("rust-toolchain.toml")).unwrap();
    let pin: toml::Value = toml::from_str(&pin).unwrap();
    let channel = pin["toolchain"]["channel"].as_str().unwrap();
    assert!(
        channel.split('.').count() == 3 && channel.split('.').all(|n| n.parse::<u32>().is_ok()),
        "a full version, not {channel}"
    );
    let mut read = 0;
    for path in yml_files(".github") {
        read += 1;
        if path.ends_with("next-rust.yml") {
            continue;
        }
        let text = std::fs::read_to_string(&path).unwrap();
        for (i, line) in text.lines().enumerate() {
            let other = [
                "rust-toolchain@",
                "rustup default",
                "cargo +",
                "RUSTUP_TOOLCHAIN",
            ]
            .iter()
            .any(|w| line.contains(w))
                || line
                    .split_once("rustup toolchain install")
                    .is_some_and(|(_, args)| !args.split('#').next().unwrap().trim().is_empty());
            assert!(!other, "{}:{}: {}", path.display(), i + 1, line.trim());
        }
    }
    assert!(read >= 8, "only {read} workflow files read");
}

/// `cargo test` passes over an `#[ignore]` test, so one that no workflow runs with
/// `--ignored` goes stale unseen: two in `tests/incremental_cross_version.rs` failed
/// from 2026-09-30 to 2026-12-25. A test nothing should run is deleted, not ignored.
#[test]
fn every_ignored_test_is_run_by_a_workflow() {
    // The test programs a workflow runs whole with `--ignored` (no name filter).
    let mut run = std::collections::BTreeSet::new();
    for path in yml_files(".github/workflows") {
        let text = std::fs::read_to_string(&path).unwrap();
        for line in text.lines().filter(|l| !l.trim_start().starts_with('#')) {
            let Some((_, args)) = line.split_once("cargo test ") else {
                continue;
            };
            let Some((ours, theirs)) = args.split_once(" -- ") else {
                continue;
            };
            if !theirs.split_whitespace().any(|a| a == "--ignored") {
                continue;
            }
            let mut words = ours.split_whitespace();
            let mut programs = Vec::new();
            let mut filtered = false;
            while let Some(word) = words.next() {
                match word {
                    "--test" => programs.extend(words.next().map(str::to_string)),
                    flag if flag.starts_with('-') => {}
                    _ => filtered = true,
                }
            }
            if !filtered {
                run.extend(programs);
            }
        }
    }
    let mut ignored = std::collections::BTreeSet::new();
    let files = Command::new("git")
        .current_dir(root())
        .args(["ls-files", "--cached", "--others", "--exclude-standard"])
        .args(["--", "tests/*.rs", ":!tests/corpus"])
        .output()
        .unwrap();
    for file in String::from_utf8(files.stdout).unwrap().lines() {
        let Ok(text) = std::fs::read_to_string(root().join(file)) else {
            continue; // deleted, not committed
        };
        if text.lines().any(|l| l.trim_start().starts_with("#[ignore")) {
            // `tests/x.rs`, or a module of it in `tests/x/`.
            let program = file["tests/".len()..].split(['/', '.']).next().unwrap();
            ignored.insert(program.to_string());
        }
    }
    assert!(ignored.contains("latency_budget"), "{ignored:?}");
    let nowhere: Vec<_> = ignored.difference(&run).collect();
    assert!(
        nowhere.is_empty(),
        "#[ignore] tests that no workflow runs: tests/{nowhere:?}. Add `--test NAME` to \
         .github/workflows/weekly-tests.yml"
    );
}

/// The tracked `.yml` files under `dir`.
fn yml_files(dir: &str) -> Vec<PathBuf> {
    let out = Command::new("git")
        .current_dir(root())
        .args(["ls-files", "--cached", "--others", "--exclude-standard"])
        .arg(dir)
        .output()
        .unwrap();
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .filter(|l| l.ends_with(".yml"))
        .map(|l| root().join(l))
        .collect()
}
