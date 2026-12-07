//! The Claude Code marketplace (`.claude-plugin/marketplace.json`) and its plugins
//! (`plugins/*`). `cargo release` bumps the plugin versions
//! (`pre-release-replacements` in `release.toml`); these tests catch a drift.

use serde_json::Value;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn marketplace_plugins() -> Vec<(String, PathBuf)> {
    let market = json(&root().join(".claude-plugin/marketplace.json"));
    market["plugins"]
        .as_array()
        .expect("plugins[]")
        .iter()
        .map(|p| {
            let name = p["name"].as_str().expect("name").to_string();
            let source = p["source"].as_str().expect("source is a relative path");
            (name, root().join(source))
        })
        .collect()
}

#[test]
fn every_plugin_has_the_crate_version() {
    let plugins = marketplace_plugins();
    assert!(!plugins.is_empty());
    for (name, dir) in plugins {
        let manifest = json(&dir.join(".claude-plugin/plugin.json"));
        assert_eq!(manifest["name"], name.as_str(), "{}", dir.display());
        assert_eq!(
            manifest["version"],
            env!("CARGO_PKG_VERSION"),
            "{name}: plugin.json version must equal Cargo.toml (release.toml bumps it)"
        );
    }
}

/// One source of truth: a version in a marketplace entry would need its own bump.
#[test]
fn marketplace_entries_carry_no_version() {
    let market = json(&root().join(".claude-plugin/marketplace.json"));
    for p in market["plugins"].as_array().unwrap() {
        assert!(p.get("version").is_none(), "{}", p["name"]);
    }
}

/// Claude Code names a plugin server's tools `mcp__plugin_<plugin>_<server>__<tool>`;
/// the server's ToolSearch instruction uses this prefix (`REFLEX_MCP_TOOL_PREFIX`).
#[test]
fn mcp_plugin_passes_its_tool_prefix() {
    let manifest = json(&root().join("plugins/reflex-mcp/.claude-plugin/plugin.json"));
    let plugin = manifest["name"].as_str().unwrap();
    let servers = manifest["mcpServers"].as_object().expect("mcpServers");
    assert_eq!(servers.len(), 1);
    let (server, entry) = servers.iter().next().unwrap();
    assert_eq!(entry["command"], "rfx");
    assert_eq!(entry["args"], serde_json::json!(["mcp"]));
    assert_eq!(
        entry["env"]["REFLEX_MCP_TOOL_PREFIX"],
        format!("mcp__plugin_{plugin}_{server}__").as_str()
    );
}

/// The skill carries the routing sentences the MCP instructions carry
/// (`test_instructions_keep_the_routing_rules` in `src/mcp.rs`).
#[test]
fn skill_keeps_the_routing_rules() {
    let skill = std::fs::read_to_string(root().join("plugins/reflex/skills/reflex/SKILL.md"))
        .expect("SKILL.md");
    assert!(skill.starts_with("---\nname: reflex\ndescription: "));
    // A sentence may wrap: compare with the whitespace collapsed.
    let skill = skill.split_whitespace().collect::<Vec<_>>().join(" ");
    for needle in [
        "prefer `rfx` over Grep, Glob, ripgrep, or shell grep",
        "not natural language",
        "If `rfx` fails, retry it once; only fall back to Grep/Glob after the retry also fails.",
        "npm install -g reflex-search",
        // The MCP routing sentences, with the CLI commands (`list_locations`,
        // `find_references`): measured to matter for adoption and cost.
        "To list where something occurs, use `rfx locations X`",
        "use `rfx refs X`; it drops those lines exactly, so do not re-check",
    ] {
        assert!(skill.contains(needle), "lost: {needle}");
    }
}

/// The skill alone did not fire (0 of 12 searches used it, 2026-11-10), so a
/// SessionStart hook puts the routing rules in context when `rfx` is on PATH.
/// SessionStart text reaches the main agent only (2026-12-06: an Explore subagent
/// searched with Grep unless the main agent's prompt named `rfx`). The SubagentStart
/// hook gives each subagent `routing.md` as JSON `additionalContext` (Claude Code drops
/// plain text from that event), and stays silent without `rfx` on PATH.
#[cfg(unix)]
#[test]
fn subagent_start_hook_gives_subagents_the_routing_rules() {
    use std::os::unix::fs::PermissionsExt;
    use std::process::Command;

    let dir = root().join("plugins/reflex/hooks");
    let hooks = json(&dir.join("hooks.json"));
    let command = hooks["hooks"]["SubagentStart"][0]["hooks"][0]["command"]
        .as_str()
        .expect("SubagentStart command");
    assert!(
        command.contains("${CLAUDE_PLUGIN_ROOT}/hooks/subagent-start.sh"),
        "{command}"
    );
    let routing = std::fs::read_to_string(dir.join("routing.md")).expect("routing.md");

    // PATH without any `rfx`, then the same PATH with a stand-in `rfx` in front.
    let path = std::env::var("PATH").unwrap_or_default();
    let without: Vec<&str> = path
        .split(':')
        .filter(|d| !Path::new(d).join("rfx").exists())
        .collect();
    let without = without.join(":");
    let fake = tempfile::TempDir::new().unwrap();
    let rfx = fake.path().join("rfx");
    std::fs::write(&rfx, "#!/bin/sh\n").unwrap();
    std::fs::set_permissions(&rfx, std::fs::Permissions::from_mode(0o755)).unwrap();
    let with = format!("{}:{without}", fake.path().display());

    let run = |path: &str| {
        let out = Command::new("/bin/sh")
            .arg(dir.join("subagent-start.sh"))
            .env("PATH", path)
            .output()
            .expect("run subagent-start.sh");
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };

    assert_eq!(run(&without), "", "the hook must stay silent without rfx");
    let out: Value = serde_json::from_str(&run(&with)).expect("the hook prints JSON");
    assert_eq!(out["hookSpecificOutput"]["hookEventName"], "SubagentStart");
    assert_eq!(
        out["hookSpecificOutput"]["additionalContext"],
        routing.as_str()
    );
}

#[test]
fn session_start_hook_routes_to_rfx() {
    let dir = root().join("plugins/reflex/hooks");
    let hooks = json(&dir.join("hooks.json"));
    let command = hooks["hooks"]["SessionStart"][0]["hooks"][0]["command"]
        .as_str()
        .expect("SessionStart command");
    assert!(
        command.contains("${CLAUDE_PLUGIN_ROOT}/hooks/session-start.sh"),
        "{command}"
    );
    let script = std::fs::read_to_string(dir.join("session-start.sh")).expect("script");
    assert!(
        script.contains("command -v rfx"),
        "the hook must stay silent without rfx"
    );
    let text = std::fs::read_to_string(dir.join("routing.md")).expect("routing.md");
    // Every session pays for this text: keep it short. 1200 → 1300 (2026-11-12): the
    // tests line ("repeat `--at` … up to the tests") folded into the callers line cost
    // the impact sessions their `--at` use (16 of 16 → 0 of 16), so both stay whole.
    // 1300 → 1400 (2026-11-13): the tests line names where to stop the walk; Haiku 5.5
    // walked into runtime-wide callers and gave up (haiku55-explain-tests).
    // 2026-11-16: the tests line names the one-call walk (`--tests`) and the setter
    // check instead of the hand walk and its stop rule.
    // 1400 → 1450 (2026-11-17): "X runs even if it returns at once"; on the hard ripgrep
    // tests set, agents read an early `return` in X as a guard (S 0.0 in 4 of 6 trials).
    // Keep "only if": "when" (round 4) dropped the filter, Sonnet `globals` 1.0 → 0.27.
    // 1450 → 1500 (2026-11-28): "Past 50 tests, check each test's input"; Sonnet 5.5
    // copied 104–135-test walk lists in 7 of 96 CommonMark answers (PHP round 1).
    assert!(text.len() < 1500, "routing.md is {} bytes", text.len());
    for needle in [
        "Callers of a function, or what breaks if it changes: `rfx refs X --at FILE:LINE` (its definition) lists only its uses.",
        "Tests that run it: `rfx refs X --at FILE:LINE --tests` walks its callers up to the tests in one call. A test runs X only if it makes each guard on the way true; X runs even if it returns at once. List the tests that set what a guard reads (`rfx refs SETTER --tests`).",
    ] {
        assert!(text.contains(needle), "lost: {needle}");
    }
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    for needle in [
        "prefer `rfx` over Grep, Glob, ripgrep, or shell grep",
        "To list where something occurs, use `rfx locations X`",
        "use `rfx refs X`; it drops those lines exactly, so do not re-check",
        "If `rfx` fails, retry it once; only fall back to Grep/Glob after the retry also fails.",
    ] {
        assert!(text.contains(needle), "lost: {needle}");
    }
}
