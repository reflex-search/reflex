# rfx (Reflex)

**What breaks if I change this?**

[![CI](https://github.com/reflex-search/reflex/actions/workflows/ci.yml/badge.svg)](https://github.com/reflex-search/reflex/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

`rfx` is a local code search engine. Point it at one definition and it shows that definition's uses, the functions that call it, and the tests that run it, not those of every other item with the same name. Where it can't tell, it says `possible`.

## Example

ripgrep has more than one `escape`, and `rg -w escape -t rust` prints 74 lines. Ask about one:

```console
$ git clone --depth 1 --branch 15.2.0 https://github.com/BurntSushi/ripgrep && cd ripgrep
$ rfx refs escape --at crates/cli/src/escape.rs:26 --tests
definition crates/cli/src/escape.rs:26 Function escape
walk to the tests: 13 tests in 2 files, 14 functions on the way
tests, grouped by the function they call (FN PATH:LINE -> ... -> target):
calling it directly (crates/cli/src/escape.rs:26):
  crates/cli/src/escape.rs: 90 empty, 96 backslash, 102 nul, 109 nl, 115 tab, ...
via pattern_from_bytes crates/cli/src/pattern.rs:67 -> escape
  crates/cli/src/pattern.rs: 165 bytes
via pattern_from_os crates/cli/src/pattern.rs:51 -> escape_os -> escape
  crates/cli/src/pattern.rs: 173 os
...
possible, not walked (10 lines; the receiver's type is not written):
...
```

We put `panic!()` at the top of that function and ran `cargo test --workspace`. Those 13 tests failed, and so did one doctest that `rfx` does not list.

The walk reads source code; it runs nothing. It can miss tests, or list ones that never reach the function. **Don't skip tests on its say-so.**

## Install

```bash
npm install -g reflex-search
# or, with Homebrew
brew install reflex-search/tap/rfx
# or the native binary, into ~/.cargo/bin
curl --proto '=https' --tlsv1.2 -LsSf https://github.com/reflex-search/reflex/releases/latest/download/reflex-search-installer.sh | sh
# or: cargo install reflex-search
```

Then, in your project:

```bash
rfx refs NAME                            # every use in code, not comments or strings
rfx refs NAME --at FILE:LINE             # only the uses of that definition
rfx refs NAME --at FILE:LINE --tests     # the tests that run it
rfx query "some text"                    # full-text search
rfx deps src/config.rs --reverse         # what imports this file
```

The index builds and updates itself.

## Connect your coding agent

```bash
rfx setup                  # every agent found on this machine
rfx setup claude codex     # or name them: claude, codex, cursor, gemini, opencode
rfx setup --dry-run        # see what it would do first
```

Claude Code gets the `reflex` plugin, which teaches the agent to run `rfx` in the shell. Codex, Cursor, Gemini CLI and OpenCode get the MCP server, `rfx mcp`, in their user settings. ([By hand](docs/ai-agent-integration.md))

## Measured, including where we lose

Compared with Claude Code's built-in search:

| Task and setup | Cost with `rfx` | Accuracy (F1) with `rfx` |
|---|---|---|
| Which tests run a function: 12 languages, Sonnet 5.5, 6 trials per arm, 2.4.0 dev builds | 0.58× (Go) to 1.03× (Ruby); cheaper in 11 | Higher in 9; lower for C#, Kotlin, C++ |
| What breaks if a function changes: tokio only, 3 trials per arm | 0.63× Haiku 5.5, 0.84× Opus 5.5, **1.01× Sonnet 5.5** | Equal or higher |
| Every use in code: Sonnet 5.5, 1 trial per task, 2.3.1 | 0.80× | 1.000 both ways in every arm |

The MCP server costs more than the plugin: 1.10× to 2.07× built-in search in our 2.0.3 test, closer to 1× in later runs. For a one-off scan of a mid-size repository, ripgrep is still a strong choice. [All results and methods](docs/BENCHMARKS.md).

## Languages and limits

- `--at` and the tests walk: Rust, Go, TypeScript, JavaScript, Python, Java, Kotlin, C#, PHP, Ruby, C, C++, Zig.
- Symbol search also reads Vue and Svelte. Swift symbols are disabled for now.
- Full-text search covers every non-binary file that is not ignored or hidden. Lock and generated files are left out unless you ask.
- Search runs offline. `rfx ask` needs an AI provider, which can be remote.
- `rfx serve` has no authentication. Keep it on localhost.

## More

[CLI and configuration](docs/CLI.md) · [MCP tools](docs/mcp-tool-cheatsheet.md) · [Architecture](docs/ARCHITECTURE.md) · [Language support](docs/language-support.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE)
