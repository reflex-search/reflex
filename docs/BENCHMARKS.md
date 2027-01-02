# Benchmarks

What `rfx` was measured on, including where it ties or loses to built-in search.

## Agent cost and accuracy

The A/B harness in [`benches/efficacy/`](../benches/efficacy/) runs Claude Code on the same
code-search questions with Reflex and with only its built-in Grep/Glob, paired per
question, on pinned checkouts of open-source projects. Ratios are Reflex ÷ built-in, so
**< 1.0 means Reflex costs less**; cost is API-equivalent. Newest results first.

**Which tests run a function, in 12 languages (2.4.0 development builds, measured up to
2026-12-01, Sonnet 5.5, held-out questions, 6 trials per arm).** The Reflex arm has the
`reflex` plugin and calls `rfx refs X --at FILE:LINE --tests`. Answer keys come from real
test runs: a marker at the start of the function records which tests reach it. Accuracy
is F1 against those keys.

| Language | Project | Cost | Accuracy, Reflex | Accuracy, built-in |
|---|---|---|---|---|
| Go | fzf, gin | **0.58×** | 0.998 | 0.995 |
| Zig | zigimg | **0.66×** | 0.994 | 0.953 |
| Rust | tokio, ripgrep | **0.68×** | 0.941 | 0.902 |
| Java | jsoup | **0.83×** | 0.967 | 0.946 |
| TypeScript | hono | **0.84×** | 0.964 | 0.955 |
| C# | YamlDotNet | 0.86× | 0.946 | 0.948 |
| Kotlin | kotlinpoet | 0.88× | 0.979 | 0.987 |
| Python | click | 0.89× | 0.956 | 0.933 |
| C | nghttp2 | 0.90× | 0.950 | 0.936 |
| PHP | league/commonmark | 0.95× | 0.943 | 0.921 |
| C++ | leveldb | 0.96× | 0.881 | 0.907 |
| Ruby | Shopify/liquid | 1.03× | 0.955 | 0.883 |

Reflex cost less in 11 of 12 languages and was more accurate in 9. It gains least where
input data, not the call graph, decides which tests reach a function (Markdown in
commonmark, HTTP/2 frames in nghttp2, compaction in leveldb): the walk then lists more
tests than run, and the agent checks them by hand. Per-language detail:
`.context/MULTI_LANGUAGE_PLAN.md` ("Standing").

**Workflow sessions (the `reflex` plugin with `rfx refs --at`, 2026-11-12 to 2026-11-14,
tokio, 3 trials per arm).** Each session is 8 questions of one kind. Cost of Reflex ÷ built-in
Grep/Glob (API-equivalent cost); accuracy is F1 against compiler-checked or test-run keys:

| Workflow | Haiku 5.5 | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| Explain a function (what it calls, which functions call it) | **0.61×**, equal accuracy | **0.82×**, equal | **0.82×**, equal |
| What breaks if a function changes (every use of *that* definition) | **0.63×**, 1.000 vs 0.986 | 1.01×, equal | **0.84×**, 1.000 vs 0.972 |
| Which unit tests run a function | 0.89×, 0.947 vs 0.982 (ripgrep: 1.09×, 0.771 vs 1.000) | 1.06×, +0.047 | not measured |

Reflex wins most where grep returns many lines that name *other* items of the same name:
`rfx refs X --at FILE:LINE` keeps only the uses of that one definition, so the agent does
not open files to check each line. Sonnet 5.5 filters those lines in its head about as well,
so impact is a tie there. The tests row predates `--tests` (2026-11-16): agents followed the
callers one `rfx refs` call at a time. The 12-language table above measures `--tests`.
Method and per-trial numbers: `.context/AGENT_EDGE_RESEARCH.md`.

**The CLI route (2.3.1 + the `reflex` plugin, 2026-11-10, Sonnet 5.5, 1 trial per task
and corpus, 12-question sessions).** Built-in Grep/Glob = 1.00:

| Sessions | `reflex` plugin (CLI) | MCP server (`alwaysLoad`) | Accuracy |
|---|---|---|---|
| 12 find-every-occurrence / where-defined / how-many-files | 0.96× weighted tokens, 0.98× cost | 1.11×, 1.07× | 1.000 in every arm |
| 12 every use in code, not in comments or strings | **0.82× weighted tokens, 0.80× cost** | 1.04×, 0.95× | 1.000 in every arm |

The CLI route costs less than MCP on every session measured: its fixed text is a 1 KB
hook, not 7.8 KB of schemas. Method and per-session numbers:
`.context/AGENT_EDGE_RESEARCH.md`.

**The MCP server (2.0.3, 2026-09-28, 8 trials per task and arm, on Reflex, ripgrep and
tokio).** Here **> 1.0 means Reflex costs more**:

| Tasks | Model | Tokens (95% CI) | Cost | Turns (median) | Accuracy |
|---|---|---|---|---|---|
| 9 find-all-usages | Opus 5.5 | **1.66** [1.05, 1.69] | 1.27× | 2 → 3 | equal (both near-perfect) |
| 9 find-all-usages | Sonnet 5 | **1.65** [1.06, 2.25] | 2.07× | 2 → 4 | Reflex more complete on 6 of 9 tasks |
| 13 comprehension / cross-module | Opus 5.5 | **1.26** [1.07, 1.30] | 1.10× | 6 → 6 (B more in 55 of 104 pairs, fewer in 27) | equal recall |

**What drives the cost.** It is round-trips, not payload. Claude Code defers MCP tool
schemas, so the first Reflex call costs an extra ToolSearch turn; Sonnet 5 also added
`check_index_status` calls. Trials where the agent ignored Reflex cost the same as the
control (1.04–1.07×); trials that used it cost 1.55–1.68×. Columnar results already save
about 20% of bytes per call, which the extra turns outweigh.

**Honest reading (2.0.3, MCP).** Reflex does not save tokens over built-in search in these agent runs.
Its value is capability: symbol-aware search, dependency analysis, `find_references` in one
call, exact counts without loading content, and more complete answers from weaker models on
large result sets. Full method, per-task tables and limits: `.context/EFFICACY-2.0.3.md`.

## Performance

Measured on a Kubernetes checkout (27,448 indexed files, 245 MB of text) on a 16-core machine with an NVMe disk, release build:

| | before 2.0.0 | 2.0.0 |
|---|---:|---:|
| `rfx index` from scratch | 532 s | **7.7 s** |
| Background symbol pass | 44.9 s | **3.4 s** |
| Symbol cache on disk | 256 MB | 29 MB |
| Peak memory while indexing | 1.37 GB | 1.05 GB |

The index files are byte-identical before and after, so query results and latency did not change with the indexing rewrite. On the Linux kernel, the symbol pass that used to stall part-way now completes in seconds.

Query latency on the 30 MB latency-harness corpus (2.0.0 medians, through a real `rfx mcp` round-trip): zero-hit search 0.07 ms, common-word first page 2.7 ms, regex `fn (get|set)_\w+` 10 ms, `find_references` 6.2 ms.

For a plain one-off scan of a mid-size repository, ripgrep remains a strong choice. Reflex is built for what a linear scan cannot do — symbol and dependency queries, and "every occurrence" on very large trees where scanning every file is the slow part.
