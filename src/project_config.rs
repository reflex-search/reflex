//! `.reflex/config.toml`, read strictly.
//!
//! The old reader took what it knew and dropped the rest with a log line nobody
//! saw. Each drop widened the index or the search instead of failing:
//!
//! - `languages = ["rsut"]` dropped the name, and an empty list means every
//!   language;
//! - `mode = "allowlst"` fell back to `tracked`;
//! - `max_file_szie = 1000`, `[indx]`, `hidden = "yes"` were ignored;
//! - an invalid `[index.exclude]` pattern excluded nothing.
//!
//! Now each of these is an error that names the key, the value and, when one is
//! close, the name that was meant. Sections that older templates wrote
//! (`[search]`, `[semantic]`, `[performance] compression_level`) have no effect
//! and are still accepted, so an old file keeps loading. `[pulse]` is read by
//! `crate::pulse::config`.

use std::path::Path;

use anyhow::Result;
use strum::IntoEnumIterator;
use toml::Value;

use crate::models::{IndexConfig, IndexMode, Language};
use crate::suggest::did_you_mean;

const SECTIONS: [&str; 3] = ["index", "performance", "pulse"];
/// Sections templates before 2.0 wrote. No effect; accepted with any content.
const RETIRED_SECTIONS: [&str; 2] = ["search", "semantic"];
/// Sections of the user config, `~/.reflex/config.toml`.
const USER_SECTIONS: [&str; 2] = ["mcp", "credentials"];
const INDEX_KEYS: [&str; 9] = [
    "languages",
    "text_tier",
    "mode",
    "hidden",
    "max_file_size",
    "follow_symlinks",
    "include",
    "exclude",
    "vendored",
];
const PERFORMANCE_KEYS: [&str; 2] = ["parallel_threads", "symbol_threads"];
/// `[performance]` keys templates before 2.0 wrote. No effect; accepted.
const RETIRED_PERFORMANCE_KEYS: [&str; 1] = ["compression_level"];

/// Parse the text of `.reflex/config.toml`. `file` names it in errors; `root`
/// anchors the include, exclude and vendored patterns.
///
/// Every problem goes in the error's own message (not a context chain): a search
/// reports a failed update with `{e}`, which shows only the outer message.
pub fn parse(root: &Path, raw: &str, file: &str) -> Result<IndexConfig> {
    let doc: toml::Table = toml::from_str(raw).map_err(|e| syntax_error(file, raw, &e))?;

    let mut cfg = IndexConfig::default();
    let mut problems = Vec::new();

    for (name, value) in &doc {
        let name = name.as_str();
        if SECTIONS.contains(&name) || RETIRED_SECTIONS.contains(&name) {
            if !value.is_table() {
                problems.push(format!("[{name}] must be a section, not a value"));
            }
        } else if USER_SECTIONS.contains(&name) {
            problems.push(format!(
                "[{name}] belongs in ~/.reflex/config.toml, not in the project's config"
            ));
        } else if INDEX_KEYS.contains(&name) || PERFORMANCE_KEYS.contains(&name) {
            let section = if INDEX_KEYS.contains(&name) {
                "index"
            } else {
                "performance"
            };
            problems.push(format!(
                "{name} is outside a section; put it under [{section}]"
            ));
        } else {
            problems.push(format!(
                "unknown section [{name}]{}",
                did_you_mean(name, SECTIONS)
            ));
        }
    }

    if let Some(index) = doc.get("index").and_then(Value::as_table) {
        read_index(root, index, &mut cfg, &mut problems);
    }
    if let Some(perf) = doc.get("performance").and_then(Value::as_table) {
        for (key, value) in perf {
            match key.as_str() {
                "parallel_threads" => {
                    if let Some(n) = count(value, "[performance] parallel_threads", &mut problems) {
                        cfg.parallel_threads = n;
                    }
                }
                "symbol_threads" => {
                    if let Some(n) = count(value, "[performance] symbol_threads", &mut problems) {
                        cfg.symbol_threads = n;
                    }
                }
                k if RETIRED_PERFORMANCE_KEYS.contains(&k) => {}
                k => problems.push(format!(
                    "unknown key [performance] {k}{}",
                    did_you_mean(k, PERFORMANCE_KEYS)
                )),
            }
        }
    }

    if problems.is_empty() {
        Ok(cfg)
    } else {
        Err(anyhow::anyhow!(
            "{file} is not valid: {}",
            problems.join("; ")
        ))
    }
}

/// `Failed to parse FILE at line N: MESSAGE`, on one line.
pub fn syntax_error(file: &str, raw: &str, e: &toml::de::Error) -> anyhow::Error {
    let line = e
        .span()
        .map(|s| format!(" at line {}", raw[..s.start].matches('\n').count() + 1))
        .unwrap_or_default();
    anyhow::anyhow!("Failed to parse {file}{line}: {}", e.message().trim())
}

fn read_index(root: &Path, index: &toml::Table, cfg: &mut IndexConfig, problems: &mut Vec<String>) {
    for (key, value) in index {
        let at = format!("[index] {key}");
        match key.as_str() {
            "languages" => {
                if let Some(names) = strings(value, &at, problems) {
                    let mut langs = Vec::new();
                    for name in names {
                        match Language::from_name(&name) {
                            Some(lang) => langs.push(lang),
                            None => problems.push(format!(
                                "{at}: unknown language \"{name}\"{}; supported: {}",
                                did_you_mean(
                                    &name.to_ascii_lowercase(),
                                    language_names().iter().map(String::as_str)
                                ),
                                Language::supported_names_help()
                            )),
                        }
                    }
                    cfg.languages = langs;
                }
            }
            "text_tier" => flag(value, &at, problems, &mut cfg.text_tier),
            "hidden" => flag(value, &at, problems, &mut cfg.hidden),
            "follow_symlinks" => flag(value, &at, problems, &mut cfg.follow_symlinks),
            "mode" => match value.as_str() {
                Some(name) => match IndexMode::from_name(name) {
                    Some(mode) => cfg.mode = mode,
                    None => problems.push(format!(
                        "{at} must be \"tracked\" or \"allowlist\", not \"{name}\"{}",
                        did_you_mean(&name.to_ascii_lowercase(), ["tracked", "allowlist"])
                    )),
                },
                None => problems.push(format!(
                    "{at} must be a string (\"tracked\" or \"allowlist\")"
                )),
            },
            "max_file_size" => match value.as_integer() {
                Some(n) if n > 0 => cfg.max_file_size = n as usize,
                _ => problems.push(format!("{at} must be a positive number of bytes")),
            },
            "include" | "exclude" | "vendored" => {
                if let Some(patterns) = pattern_table(key, value, problems) {
                    for pattern in &patterns {
                        if let Some(why) = invalid_pattern(root, key, pattern) {
                            problems.push(format!(
                                "[index.{key}] pattern \"{pattern}\" is invalid: {why}"
                            ));
                        }
                    }
                    match key.as_str() {
                        "include" => cfg.include_patterns = patterns,
                        "exclude" => cfg.exclude_patterns = patterns,
                        _ => cfg.vendored_patterns = patterns,
                    }
                }
            }
            k => problems.push(format!(
                "unknown key [index] {k}{}",
                did_you_mean(k, INDEX_KEYS)
            )),
        }
    }
}

/// Canonical language names (`rust`, `csharp`, …) for a did-you-mean.
fn language_names() -> Vec<String> {
    Language::iter()
        .filter_map(|lang| {
            let name = serde_json::to_value(lang).ok()?.as_str()?.to_string();
            Language::from_name(&name).map(|_| name)
        })
        .collect()
}

fn flag(value: &Value, at: &str, problems: &mut Vec<String>, out: &mut bool) {
    match value.as_bool() {
        Some(b) => *out = b,
        None => problems.push(format!("{at} must be true or false, not {value}")),
    }
}

/// A thread count: an integer, 0 or more (0 = automatic).
fn count(value: &Value, at: &str, problems: &mut Vec<String>) -> Option<usize> {
    match value.as_integer() {
        Some(n) if n >= 0 => Some(n as usize),
        _ => {
            problems.push(format!("{at} must be 0 (automatic) or a positive number"));
            None
        }
    }
}

fn strings(value: &Value, at: &str, problems: &mut Vec<String>) -> Option<Vec<String>> {
    let list = value.as_array().and_then(|items| {
        items
            .iter()
            .map(|v| v.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()
    });
    if list.is_none() {
        problems.push(format!("{at} must be a list of strings"));
    }
    list
}

/// `[index.include] patterns = [...]`: a section with one key.
fn pattern_table(key: &str, value: &Value, problems: &mut Vec<String>) -> Option<Vec<String>> {
    let Some(table) = value.as_table() else {
        problems.push(format!(
            "[index] {key} must be a section: write [index.{key}] patterns = [...]"
        ));
        return None;
    };
    let mut patterns = Some(Vec::new());
    for (k, v) in table {
        if k == "patterns" {
            patterns = strings(v, &format!("[index.{key}] patterns"), problems);
        } else {
            problems.push(format!(
                "unknown key [index.{key}] {k}{}",
                did_you_mean(k, ["patterns"])
            ));
        }
    }
    patterns
}

/// Why the walker or the vendor rules would skip this pattern, if they would.
fn invalid_pattern(root: &Path, key: &str, pattern: &str) -> Option<String> {
    if key == "vendored" {
        let mut builder = ignore::gitignore::GitignoreBuilder::new(root);
        return builder.add_line(None, pattern).err().map(|e| e.to_string());
    }
    let pattern = if key == "exclude" {
        format!("!{}", pattern.trim_start_matches('!'))
    } else {
        pattern.to_string()
    };
    ignore::overrides::OverrideBuilder::new(root)
        .add(&pattern)
        .err()
        .map(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(raw: &str) -> IndexConfig {
        parse(Path::new("/repo"), raw, "config.toml").unwrap()
    }

    fn parse_err(raw: &str) -> String {
        parse(Path::new("/repo"), raw, "config.toml")
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn the_template_and_an_old_template_load() {
        let cfg = parse_ok(
            "[index]\nlanguages = [\"rust\", \"py\"]\ntext_tier = false\nmode = \"allowlist\"\n\
             hidden = true\nmax_file_size = 1000\nfollow_symlinks = true\n\
             [index.include]\npatterns = [\"src/**\"]\n[index.exclude]\npatterns = [\"*.gen.rs\"]\n\
             [index.vendored]\npatterns = [\"libs/\"]\n\
             [performance]\nparallel_threads = 4\nsymbol_threads = 2\ncompression_level = 3\n\
             [search]\ndefault_limit = 100\nfuzzy_threshold = 0.8\n\
             [semantic]\nprovider = \"openrouter\"\n\
             [pulse.docs]\nlibrary = true\n",
        );
        assert_eq!(cfg.languages, vec![Language::Rust, Language::Python]);
        assert!(!cfg.text_tier && cfg.hidden && cfg.follow_symlinks);
        assert_eq!(cfg.mode, IndexMode::Allowlist);
        assert_eq!(cfg.max_file_size, 1000);
        assert_eq!(cfg.include_patterns, vec!["src/**"]);
        assert_eq!(cfg.exclude_patterns, vec!["*.gen.rs"]);
        assert_eq!(cfg.vendored_patterns, vec!["libs/"]);
        assert_eq!((cfg.parallel_threads, cfg.symbol_threads), (4, 2));
        assert_eq!(parse_ok("").languages, Vec::<Language>::new());
    }

    /// Each of these loaded before, as a wider index or the default.
    #[test]
    fn each_mistake_is_an_error_that_names_the_fix() {
        for (raw, says) in [
            (
                "[index]\nlanguages = [\"rsut\"]",
                "unknown language \"rsut\" (did you mean \"rust\"?)",
            ),
            (
                "[index]\nmode = \"allowlst\"",
                "[index] mode must be \"tracked\" or \"allowlist\", not \"allowlst\" (did you mean \"allowlist\"?)",
            ),
            (
                "[index]\nmax_file_szie = 1000",
                "unknown key [index] max_file_szie (did you mean \"max_file_size\"?)",
            ),
            (
                "[indx]\nhidden = true",
                "unknown section [indx] (did you mean \"index\"?)",
            ),
            (
                "[index]\nhidden = \"yes\"",
                "[index] hidden must be true or false, not \"yes\"",
            ),
            (
                "[index]\nmax_file_size = -1",
                "[index] max_file_size must be a positive number",
            ),
            (
                "[index]\nlanguages = \"rust\"",
                "[index] languages must be a list of strings",
            ),
            (
                "[index]\nexclude = [\"vendor/\"]",
                "[index] exclude must be a section: write [index.exclude] patterns = [...]",
            ),
            (
                "[index.exclude]\npatterns = [\"src/[a-\"]",
                "[index.exclude] pattern \"src/[a-\" is invalid",
            ),
            (
                "[index.exclude]\npattern = [\"x\"]",
                "unknown key [index.exclude] pattern (did you mean \"patterns\"?)",
            ),
            (
                "[performance]\nparallel_threads = -2",
                "[performance] parallel_threads must be 0",
            ),
            (
                "[performance]\nthreads = 2",
                "unknown key [performance] threads",
            ),
            (
                "[mcp]\nextra_tools = []",
                "[mcp] belongs in ~/.reflex/config.toml",
            ),
            (
                "languages = [\"rust\"]",
                "languages is outside a section; put it under [index]",
            ),
            ("index = 5", "[index] must be a section"),
        ] {
            let msg = parse_err(raw);
            assert!(msg.contains(says), "{raw:?}: {msg}");
            assert!(msg.starts_with("config.toml is not valid: "), "{msg}");
        }
    }

    #[test]
    fn every_problem_is_reported_at_once() {
        let msg = parse_err("[index]\nhidden = 1\nmode = \"x\"\n[perf]\n");
        assert!(msg.contains("[index] hidden"), "{msg}");
        assert!(msg.contains("[index] mode"), "{msg}");
        assert!(msg.contains("[perf]"), "{msg}");
    }

    #[test]
    fn a_syntax_error_names_its_line() {
        let msg = parse_err("[index]\nhidden = true\nmode = \n");
        assert!(
            msg.starts_with("Failed to parse config.toml at line 3: "),
            "{msg}"
        );
    }
}
