# Environment variables

Every environment variable Reflex reads at run time. Generated from `src/env_vars.rs` by
`cargo test --lib env_vars::tests::write_environment_doc -- --ignored`.
Do not edit: change the table, then run that command.

A value its row does not accept stops every `rfx` command with an error that names the valid values.
An empty value counts as unset.

## Settings

Each changes what Reflex does. Set it in the shell, or in the `env` of an MCP server's config.

| Variable | Value | What it does |
| --- | --- | --- |
| `REFLEX_SYMBOL_THREADS` | a whole number above 0 | Threads for the background symbol pass (`rfx index-symbols-internal`). Overrides `[performance] symbol_threads`; default half the cores, up to 32. |
| `REFLEX_INDEX_BATCH_FILES` | a whole number above 0 | Most files `rfx index` reads in one batch. Default 5000. |
| `REFLEX_INDEX_BATCH_BYTES` | a whole number above 0 | Most bytes `rfx index` reads in one batch. Default 48 MiB. |
| `REFLEX_FRESHNESS_TTL_MS` | a whole number, 0 included | Milliseconds a freshness verdict is reused by one process. `0` checks on every call. Default 1000. |
| `REFLEX_SQLITE_JOURNAL` | one of `WAL`, `DELETE`, `TRUNCATE`, `PERSIST`, `MEMORY`, `OFF` | SQLite journal mode of `.reflex/meta.db`. Default `WAL`; a file system that refuses the mode gets SQLite's default. |
| `REFLEX_ALLOW_SCHEMA_REBUILD` | `1`, `0`, `true`, `false`, `on`, `off`, `yes` or `no` | On: `rfx index` writes to a cache that another Reflex release stamped, instead of refusing. Unlike `--force`, it does not clear the cache first. Default off. |
| `REFLEX_MCP_TOOL_PREFIX` | text | The tool prefix the MCP instructions' ToolSearch line uses. Default `mcp__reflex__`; the `reflex-mcp` plugin sets its own. |
| `REFLEX_HOME` | text | The home directory that holds `~/.reflex/`. Default `HOME`, then `USERPROFILE`, then the OS's lookup. |
| `REFLEX_PROVIDER` | text | `rfx ask`: the LLM provider (`openai`, `anthropic`, `openrouter`, `openai-compatible`). Overrides `~/.reflex/config.toml`. |
| `REFLEX_MODEL` | text | `rfx ask`: the model. Overrides `~/.reflex/config.toml`. |
| `REFLEX_LLM_TIMEOUT_SECONDS` | a whole number above 0 | `rfx ask`: seconds to wait for the LLM. Overrides `~/.reflex/config.toml`. |
| `OPENAI_COMPATIBLE_BASE_URL` | text | `rfx ask` with `openai-compatible`: the server's URL, when `~/.reflex/config.toml` has none. |
| `OPENAI_COMPATIBLE_MODEL` | text | `rfx ask` with `openai-compatible`: the model, when `~/.reflex/config.toml` has none. |
| `REFLEX_PULSE_HOME` | text | `rfx pulse`: where the docs-site runtime is kept. Default `~/.reflex/pulse`. |
| `REFLEX_PULSE_NODE` | text | `rfx pulse`: the Node binary. Default `node` on `PATH`. |
| `REFLEX_PULSE_RUNTIME` | text | `rfx pulse`: a directory with the runtime's `node_modules` (CI caches, air-gapped mirrors), used instead of an install. |
| `REFLEX_PULSE_MIRROR` | text | `rfx pulse`: the base URL the runtime is downloaded from, instead of the release. |

## Credentials (`rfx ask`)

API keys for `rfx ask`. A key in `~/.reflex/config.toml` is used first.

| Variable | Value | What it does |
| --- | --- | --- |
| `REFLEX_AI_API_KEY` | text | A key for whichever provider is chosen. |
| `OPENAI_API_KEY` | text | The OpenAI key. |
| `ANTHROPIC_API_KEY` | text | The Anthropic key. |
| `OPENROUTER_API_KEY` | text | The OpenRouter key. |
| `OPENAI_COMPATIBLE_API_KEY` | text | The key of an OpenAI-compatible server (optional: local servers need none). |

## Benchmark arms

Each turns a measured default off, for a benchmark arm in `benches/efficacy`. Leave them unset.

| Variable | Value | What it does |
| --- | --- | --- |
| `REFLEX_MCP_COLUMNAR` | `1`, `0`, `true`, `false`, `on`, `off`, `yes` or `no` | Off: `search_code` answers in the old `results[]` shape, not columns. Default on. |
| `REFLEX_MCP_GROUPED` | `1`, `0`, `true`, `false`, `on`, `off`, `yes` or `no` | Off: `list_locations` answers a flat `[{path, line}]` array, not `{path: [line]}`. Default on. |
| `REFLEX_MCP_HIDDEN_PARAMS` | `1`, `0`, `true`, `false`, `on`, `off`, `yes` or `no` | Off: the search schemas list the hidden parameters too (`exclude`, `force`, …). Default on. |
| `REFLEX_MCP_AT_TESTS` | `1`, `0`, `true`, `false`, `on`, `off`, `yes` or `no` | Off: `find_references` does not list `at` and `tests`, and the instructions leave out the walk routes. Default on. |

## Diagnostics

Each adds diagnostic output.

| Variable | Value | What it does |
| --- | --- | --- |
| `REFLEX_MCP_TIMING` | `1`, `0`, `true`, `false`, `on`, `off`, `yes` or `no` | On: `search_code` answers carry per-phase `timings`. Default off. |
| `REFLEX_BIND_DEBUG` | set (not empty) or unset | When set, the Rust binder prints each receiver type it resolves to stderr. |

## Standard variables

Defined by other tools; Reflex reads each as they do.

| Variable | Value | What it does |
| --- | --- | --- |
| `NO_COLOR` | set (not empty) or unset | When set, CLI output has no colour (no-color.org). |
| `EDITOR` | text | Interactive mode opens a result in it. Default `vim`. |
| `TERM` | text | Interactive mode reads the terminal's features from it. |
| `TERM_PROGRAM` | text | Interactive mode reads the terminal's features from it. |
| `COLORFGBG` | text | Interactive mode picks a light or dark theme from it. |
| `HOME` | text | The home directory, after `REFLEX_HOME`. |
| `WORKSPACE_FOLDER_PATHS` | text | The folder an editor has open (set by Cursor); `rfx mcp --editor-workspace` searches it. |
| `USERPROFILE` | text | The home directory on Windows, after `REFLEX_HOME` and `HOME`. |

## Ignored tests

Read only by a test that is ignored by default.

| Variable | Value | What it does |
| --- | --- | --- |
| `REFLEX_GO_TREE` | text | A Go source tree (Kubernetes) for the ignored Go API tests. |
| `PULSE_PY_REPO` | text | A Python repository for the ignored Python API test. |
