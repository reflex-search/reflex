# Environment variables

Every environment variable Reflex reads at run time. Generated from `src/env_vars.rs` by
`cargo test --lib env_vars::tests::write_environment_doc -- --ignored`.
Do not edit: change the table, then run that command.

## Settings

Each changes what Reflex does. Set it in the shell, or in the `env` of an MCP server's config.

| Variable | What it does |
| --- | --- |
| `REFLEX_SYMBOL_THREADS` | Threads for the background symbol pass (`rfx index-symbols-internal`). Overrides `[performance] symbol_threads`; default half the cores, up to 32. |
| `REFLEX_INDEX_BATCH_FILES` | Most files `rfx index` reads in one batch. Default 5000. |
| `REFLEX_INDEX_BATCH_BYTES` | Most bytes `rfx index` reads in one batch. Default 48 MiB. |
| `REFLEX_FRESHNESS_TTL_MS` | Milliseconds a freshness verdict is reused by one process. `0` checks on every call. Default 1000. |
| `REFLEX_SQLITE_JOURNAL` | SQLite journal mode of `.reflex/meta.db`. Default `WAL`; a file system that refuses it gets SQLite's default. |
| `REFLEX_ALLOW_SCHEMA_REBUILD` | When set, `rfx index` writes to a cache that another Reflex release stamped, instead of refusing. Unlike `--force`, it does not clear the cache first. |
| `REFLEX_MCP_TOOL_PREFIX` | The tool prefix the MCP instructions' ToolSearch line uses. Default `mcp__reflex__`; the `reflex-mcp` plugin sets its own. |
| `REFLEX_HOME` | The home directory that holds `~/.reflex/`. Default `HOME`, then `USERPROFILE`, then the OS's lookup. |
| `REFLEX_PROVIDER` | `rfx ask`: the LLM provider (`openai`, `anthropic`, `openrouter`, `openai-compatible`). Overrides `~/.reflex/config.toml`. |
| `REFLEX_MODEL` | `rfx ask`: the model. Overrides `~/.reflex/config.toml`. |
| `REFLEX_LLM_TIMEOUT_SECONDS` | `rfx ask`: seconds to wait for the LLM. Overrides `~/.reflex/config.toml`. |
| `OPENAI_COMPATIBLE_BASE_URL` | `rfx ask` with `openai-compatible`: the server's URL, when `~/.reflex/config.toml` has none. |
| `OPENAI_COMPATIBLE_MODEL` | `rfx ask` with `openai-compatible`: the model, when `~/.reflex/config.toml` has none. |
| `REFLEX_PULSE_HOME` | `rfx pulse`: where the docs-site runtime is kept. Default `~/.reflex/pulse`. |
| `REFLEX_PULSE_NODE` | `rfx pulse`: the Node binary. Default `node` on `PATH`. |
| `REFLEX_PULSE_RUNTIME` | `rfx pulse`: a directory with the runtime's `node_modules` (CI caches, air-gapped mirrors), used instead of an install. |
| `REFLEX_PULSE_MIRROR` | `rfx pulse`: the base URL the runtime is downloaded from, instead of the release. |

## Credentials (`rfx ask`)

API keys for `rfx ask`. A key in `~/.reflex/config.toml` is used first.

| Variable | What it does |
| --- | --- |
| `REFLEX_AI_API_KEY` | A key for whichever provider is chosen. |
| `OPENAI_API_KEY` | The OpenAI key. |
| `ANTHROPIC_API_KEY` | The Anthropic key. |
| `OPENROUTER_API_KEY` | The OpenRouter key. |
| `OPENAI_COMPATIBLE_API_KEY` | The key of an OpenAI-compatible server (optional: local servers need none). |

## Benchmark arms

Each turns a measured default off, for a benchmark arm in `benches/efficacy`. Leave them unset.

| Variable | What it does |
| --- | --- |
| `REFLEX_MCP_COLUMNAR` | `0` (`false`, `off`, `no`): `search_code` answers in the old `results[]` shape, not columns. |
| `REFLEX_MCP_GROUPED` | `0`: `list_locations` answers a flat `[{path, line}]` array, not `{path: [line]}`. |
| `REFLEX_MCP_HIDDEN_PARAMS` | `0`: the search schemas list the hidden parameters too (`exclude`, `force`, …). |
| `REFLEX_MCP_AT_TESTS` | `0`: `find_references` does not list `at` and `tests`, and the instructions leave out the walk routes. |

## Diagnostics

Each adds diagnostic output.

| Variable | What it does |
| --- | --- |
| `REFLEX_MCP_TIMING` | `1` (`true`, `on`, `yes`): `search_code` answers carry per-phase `timings`. |
| `REFLEX_BIND_DEBUG` | When set, the Rust binder prints each receiver type it resolves to stderr. |

## Standard variables

Defined by other tools; Reflex reads each as they do.

| Variable | What it does |
| --- | --- |
| `NO_COLOR` | When set, CLI output has no colour (no-color.org). |
| `EDITOR` | Interactive mode opens a result in it. Default `vim`. |
| `TERM` | Interactive mode reads the terminal's features from it. |
| `TERM_PROGRAM` | Interactive mode reads the terminal's features from it. |
| `COLORFGBG` | Interactive mode picks a light or dark theme from it. |
| `HOME` | The home directory, after `REFLEX_HOME`. |
| `USERPROFILE` | The home directory on Windows, after `REFLEX_HOME` and `HOME`. |

## Ignored tests

Read only by a test that is ignored by default.

| Variable | What it does |
| --- | --- |
| `REFLEX_GO_TREE` | A Go source tree (Kubernetes) for the ignored Go API tests. |
| `PULSE_PY_REPO` | A Python repository for the ignored Python API test. |
