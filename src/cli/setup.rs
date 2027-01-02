//! `rfx setup`: register Reflex with the coding agents on this machine.
//!
//! Claude Code gets the `reflex` plugin (it cost less than the MCP server, see
//! docs/BENCHMARKS.md); the others get `rfx mcp` as a user-level MCP server, added by
//! the agent's own command. Cursor has none, so its `mcp.json` is edited here.

use anyhow::{Context, Result, bail};
use clap::ValueEnum;
use serde_json::{Value, json};
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use super::Reported;
use crate::semantic::config::user_home_dir;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Agent {
    Claude,
    Codex,
    Cursor,
    Gemini,
    Opencode,
}

impl Agent {
    fn title(self) -> &'static str {
        match self {
            Agent::Claude => "Claude Code",
            Agent::Codex => "Codex",
            Agent::Cursor => "Cursor",
            Agent::Gemini => "Gemini CLI",
            Agent::Opencode => "OpenCode",
        }
    }

    fn programs(self) -> &'static [&'static str] {
        match self {
            Agent::Claude => &["claude"],
            Agent::Codex => &["codex"],
            Agent::Cursor => &["cursor-agent", "cursor"],
            Agent::Gemini => &["gemini"],
            Agent::Opencode => &["opencode"],
        }
    }

    /// The agent's own commands that register Reflex; each can be run again.
    fn commands(self) -> &'static [&'static [&'static str]] {
        match self {
            Agent::Claude => &[
                &["plugin", "marketplace", "add", "reflex-search/reflex"],
                &["plugin", "install", "reflex@reflex"],
            ],
            Agent::Codex => &[&["mcp", "add", "reflex", "--", "rfx", "mcp"]],
            Agent::Cursor => &[],
            Agent::Gemini => &[&["mcp", "add", "-s", "user", "reflex", "rfx", "mcp"]],
            Agent::Opencode => &[&["mcp", "add", "reflex", "--", "rfx", "mcp"]],
        }
    }

    fn installed(self) -> bool {
        self.programs().iter().any(|p| find(p).is_some())
            || (self == Agent::Cursor && cursor_dir().is_some_and(|dir| dir.is_dir()))
    }

    fn set_up(self, dry_run: bool) -> Result<()> {
        if self == Agent::Cursor {
            return set_up_cursor(dry_run);
        }
        let name = self.programs()[0];
        // A dry run prints the commands for an agent that is not installed, too.
        let program = match find(name) {
            Some(program) => program,
            None if dry_run => name.to_string(),
            None => bail!("`{name}` is not on PATH"),
        };
        for args in self.commands() {
            let line = format!("{name} {}", args.join(" "));
            println!("  $ {line}");
            if !dry_run {
                let status = Command::new(&program).args(*args).status()?;
                if !status.success() {
                    bail!("`{line}` failed ({status})");
                }
            }
        }
        Ok(())
    }
}

/// The name that runs `program`, or `None` when it is not on PATH. A CLI installed by
/// npm is a `.cmd` file on Windows, which is found only by its full name.
fn find(program: &str) -> Option<String> {
    let mut names = vec![program.to_string()];
    if cfg!(windows) {
        names.push(format!("{program}.cmd"));
    }
    names.into_iter().find(|name| {
        Command::new(name)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok()
    })
}

fn cursor_dir() -> Option<PathBuf> {
    user_home_dir().map(|home| home.join(".cursor"))
}

/// `old` (Cursor's `mcp.json`) with the `reflex` server added or replaced, or `None`
/// when it already has it. Cursor starts a user-level server outside the project, hence
/// `--editor-workspace`.
fn cursor_config(old: &str) -> Result<Option<String>> {
    let mut config: Value = if old.trim().is_empty() {
        json!({})
    } else {
        serde_json::from_str(old).context("not plain JSON")?
    };
    let servers = config
        .as_object_mut()
        .context("not a JSON object")?
        .entry("mcpServers")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .context("`mcpServers` is not an object")?;
    let reflex = json!({
        "type": "stdio",
        "command": "rfx",
        "args": ["mcp", "--editor-workspace"],
    });
    if servers.get("reflex") == Some(&reflex) {
        return Ok(None);
    }
    servers.insert("reflex".to_string(), reflex);
    Ok(Some(serde_json::to_string_pretty(&config)? + "\n"))
}

fn set_up_cursor(dry_run: bool) -> Result<()> {
    let path = cursor_dir().context("no home directory")?.join("mcp.json");
    let old = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e).context(format!("reading {}", path.display())),
    };
    let new = cursor_config(&old).with_context(|| {
        format!(
            "{} left as it is; add a `reflex` server to it by hand: command `rfx`, args [\"mcp\", \"--editor-workspace\"]",
            path.display()
        )
    })?;
    let Some(new) = new else {
        println!("  {} already has it", path.display());
        return Ok(());
    };
    println!("  write the `reflex` server to {}", path.display());
    if dry_run {
        return Ok(());
    }
    // Through a symlink (a dotfiles repository), and with the old file's mode: the
    // file can hold other servers' API keys.
    let target = fs::canonicalize(&path).unwrap_or(path);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = crate::atomic_write::tmp_path_for(&target);
    if target.exists() {
        fs::copy(&target, &tmp)?;
    }
    fs::write(&tmp, new)?;
    crate::atomic_write::atomic_replace(&tmp, &target)?;
    Ok(())
}

pub(super) fn handle_setup(agents: Vec<Agent>, dry_run: bool) -> Result<()> {
    let agents = if agents.is_empty() {
        let mut found = Agent::value_variants().to_vec();
        found.retain(|agent| agent.installed());
        found
    } else {
        agents
    };
    if agents.is_empty() {
        bail!("no coding agent found. Name one: rfx setup claude|codex|cursor|gemini|opencode");
    }
    if find("rfx").is_none() {
        eprintln!("Warning: `rfx` is not on PATH; the agents start it by that name.");
    }
    let mut failed = false;
    for agent in agents {
        println!("{}:", agent.title());
        if let Err(e) = agent.set_up(dry_run) {
            eprintln!("  failed: {e:#}");
            failed = true;
        }
    }
    if failed {
        return Err(Reported.into());
    }
    if !dry_run {
        println!("Start a new agent session to use Reflex.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::cursor_config;

    #[test]
    fn cursor_config_adds_reflex_and_keeps_the_rest() {
        let old =
            r#"{"mcpServers": {"other": {"command": "x"}, "reflex": {"command": "old"}}, "k": 1}"#;
        let new = cursor_config(old).unwrap().unwrap();
        let value: serde_json::Value = serde_json::from_str(&new).unwrap();
        assert_eq!(value["mcpServers"]["other"]["command"], "x");
        assert_eq!(
            value["mcpServers"]["reflex"]["args"][1],
            "--editor-workspace"
        );
        assert_eq!(value["k"], 1);
        assert_eq!(cursor_config(&new).unwrap(), None);
        assert!(cursor_config("").unwrap().is_some());
    }

    #[test]
    fn cursor_config_refuses_what_it_would_damage() {
        assert!(cursor_config("// comment\n{}").is_err());
        assert!(cursor_config("[]").is_err());
        assert!(cursor_config(r#"{"mcpServers": []}"#).is_err());
    }
}
