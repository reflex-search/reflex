## [Unreleased]

### Added

- **`rfx impact PATH:LINE`** answers "what breaks if I change this?" in one command: the
  uses of the function on that line (or around it), each with the function it is in, then
  the tests that run it and the call chain from each. `--json` gives the two
  `find_references` answers (`uses`, `tests`).
- **`rfx setup` connects Reflex to your coding agents.** Claude Code gets the `reflex`
  plugin; Codex, Cursor, Gemini CLI and OpenCode get `rfx mcp` in their user settings.
  `rfx setup --dry-run` prints the steps. `rfx mcp --editor-workspace` searches the
  folder Cursor has open.

### Fixed

- **The tests walk is several times faster** (`rfx refs X --at path:line --tests`). It
  parsed the same files again for every function it visited. On Reflex's own code
  `classify` went from 56 s to 5 s and `slugify` from 69 s to 6 s; on ripgrep 15.2.0
  `Override::matched` from 17 s to 7 s.
- **Rust: a method call with the wrong number of arguments is no longer a use.**
  `conn.execute(sql, [])`, on a receiver with no written type, was read as
  `Cli::execute(self)`, and the walk listed tests that never run it.
- **Rust: `Type::method` through `use a::Type as Other;` names `Type`.** It was
  `possible`, and the walk followed it into tests that never run the function.

### Changed

- **A path outside the index is refused by every command and tool that takes one.**
  `rfx context --path`, MCP `gather_context` and `rfx ask` listed any directory, and
  `rfx refs --at` / `find_references` `at` took a definition from a file outside, all with
  `can_trust_results: true`. `gather_context` with `path: "/"` walked the whole disk and
  held up `rfx mcp`. They now give the error `rfx deps` gives (`… is outside the indexed
  root`), as the PATH arguments of `query`, `refs` and `locations` do. `--at` now also
  finds a file under the root given by its absolute path or as `../root/x.rs`.
- **`rfx query --ast` refuses `--symbols`, `--regex`, `--contains`, `--ignore-case` and
  `--exact`.** An AST pattern is not text, so each was accepted and ignored.
- **`find_references` / `rfx refs` with `at` or `tests` read `limit` and `offset`.** They
  listed every use. `pagination` then counts the uses kept. A walk (`at` with `tests`)
  still lists every test, and says so in `warnings`.
- **`rfx serve` `/query?paths=true` answers `{status, can_trust_results, paths,
  total_files}`**, as MCP `search_code` with `paths: true` and `rfx query --paths
  --json` do. It answered the full search shape, one match per file. A client that
  reads `results[].path` must read `paths`, and `pagination.has_more` is now
  `has_more` (only there when a `limit` cut the list). `total_files` counts the paths
  in the answer. The first match of each file, `pagination.total` and
  `dependencies=true` need a request without `paths=true`, whose answer is unchanged.
- **`rfx query --count --json` gives the MCP `mode: "count"` answer**: it adds `files`
  (how many files match) and `pattern`. `count`, `status` and `can_trust_results` are
  unchanged.
- **MCP `analyze` with `kind: "summary"` and `rfx analyze --json` give one answer.**
  MCP `islands` is now the CLI's object, `{total_components, multi_file, singletons}`: a
  client that reads the number must read `islands.total_components`. MCP always gives
  `vendored_files` (it was left out when 0). The CLI leaves `warnings` out when there is
  none (it was `[]`).
- **MCP `gather_context` answers JSON**, the `rfx context --json` answer, with `status`
  and `can_trust_results`. It answered text, which did not say whether the index was
  fresh. With no section named it still gives 2 of the 7 (`project_type` and
  `entry_points`) and a `hint` that names the others. The default `depth` is 1, as in
  the CLI (it was 2). `rfx context` still prints text without `--json`.
- **`action_required` in a stale answer is `rfx index` in the CLI's `--json`, `rfx serve`
  and the library.** `rfx query`, `analyze`, `context`, `stats`, `list-files` and `/query` named `index_project`, an MCP tool
  their reader cannot call; `rfx refs`, `locations` and `deps` already said `rfx index`.
  MCP still names `index_project` when it lists that tool (`rfx mcp --no-update`).
- **MCP `analyze` and `rfx analyze --json` give one answer for each list.** Both come
  from one function.
  - `rfx analyze --hotspots`, `--circular`, `--unused` and `--islands` with `--json`
    carry the low-resolution warning in `warnings`, also with `--count`. It was on
    stderr only.
  - MCP `kind: "islands"` carries `filter` (`min_size`, `max_size`, `excluded_count`,
    `total_components`) when the size filter leaves out a component. The CLI has it on an
    empty page too.
  - `rfx analyze --unused` refuses an unknown `--sort`, and with `--limit 0` prints one
    line, as the other lists do.
- **`rfx analyze` reads `--glob` and `--exclude`.** Both were accepted and ignored: the
  answer was the whole graph's.
  - They choose results, not edges: a cycle or an island is listed whole when one of its
    files passes, and an import count is the count in the whole graph. Patterns that match
    no file of the graph give a `hint`.
  - They need `--circular`, `--hotspots`, `--unused` or `--islands`; the summary refuses
    them.
  - `--force` is gone from `rfx analyze`. It never did anything there.
  - `rfx analyze --format json` without a list flag prints JSON (it printed the text).
    `rfx analyze` and `rfx deps` refuse an unknown `--format` in every case.
- **`docs/language-support.md` has an import forms table.** Six columns, decided for
  every language and each held to `get_dependencies` by a probe: internal imports,
  aliases (`import a.b as c`), groups (`use crate::{a, b}`), split lines (a statement
  over several lines), stdlib, and package roots (`use crate::Item` reaches `lib.rs`).
- **The tests walk checks settings in Python.** `rfx refs X --at FILE:LINE --tests`
  (and MCP `find_references` with `at` and `tests`) leaves out a Python test that never
  turns on a setting every path to X needs (`if c.term is not None`, `unless
  self.epilog`), and lists it under `unset`, as it does for Rust. A test sets a word
  by a keyword argument, an attribute, a dict key, a command-line flag or a fixture.
  A word the library can turn on by itself (an on default, a value a constructor
  computes) is no setting. On rich, `Control.home` lists 38 tests instead of 351.

### Fixed

- **The import graph reads how a TypeScript or JavaScript project is set up.** These
  imports were listed as `external`, so nothing said that a link was missing. In Airflow's
  web app 4,092 of 6,988 imports now reach a file (1,212 before). Read now:
  - `extends` and `references` of `tsconfig.json`, `baseUrl` without `paths`, every target
    of an alias, and `jsconfig.json`;
  - packages of an npm, yarn, bun or pnpm workspace that import each other by name; when
    `package.json` names a built file, its source is found (`dist/button.js` →
    `src/button.ts`);
  - `#` names of `"imports"` in `package.json`.
  An alias into `node_modules` is `external` now, not a project file that is missing. An
  edit of a `package.json` resolves every import again only when it changes one of these
  names.
- **The import graph sees every way TypeScript and JavaScript name a project file.** In
  zod 4 no internal import reached its file (0 of 268; now 366 of 366), and 101 files were
  listed as unused (now 8). New links:
  - `export … from './a'` and `import a = require('./a')` had no row in `rfx deps`, MCP
    `get_dependencies` and `rfx analyze`;
  - `./a.js` for `a.ts` or `a.tsx` (and `.jsx`, `.mjs`, `.cjs` for their sources), `./a.mts`,
    `./types` for `types.d.ts`, and `..`, `.` for a folder's index file.
  `rfx analyze --circular` can show cycles through re-exports that it did not see before.
  `{ type X }` is named `X` in `symbols`, not `type`.
- **A path alias of the `tsconfig.json` at the project root works in every folder.** It was
  used only for files beside the config, so in most TypeScript projects `@/lib/a` was an
  external package: `rfx deps --reverse` and `get_dependencies` answered no importers with
  `can_trust_results: true`, and `rfx analyze --unused` listed files that are used. Svelte
  files used no path alias at all, wherever the config was. The next command rebuilds an
  index made by an older version.
- **A symbol search stops at its time limit.** With `--symbols`, `--kind` or
  `find_references`, a search that had to parse files went on to the last one:
  `--timeout 1` took 3 s and gave no error. It now gives the `Query timeout exceeded`
  error, as an AST search does, and keeps what it parsed: the same search run again goes
  further. The limit is 30 s unless `--timeout` says otherwise (`0`: none).
- **`rfx clear` and `rfx index --force` no longer fail just after an index run.** They
  could stop with `No such file or directory` or `Another indexer is already running`:
  the background symbol pass still used the cache. They now ask it to stop first, as
  `rfx index` does, and the pass no longer compacts the cache under `index.lock`.
- **`rfx ask` and Pulse work again with no model set** (#137). The default models were
  out of service or about to be:

  | provider | was | now |
  | --- | --- | --- |
  | `openai` | `gpt-4o-mini` (shuts down 2027-01-14) | `gpt-6-luna` |
  | `anthropic` | `claude-3-5-haiku-20241022` (retired) | `claude-haiku-5-5` |
  | `openrouter` | `anthropic/claude-sonnet-4` (retired by Anthropic) | `anthropic/claude-haiku-5.5` |

  `rfx llm config` recommends the same models (it recommended `gpt-5.1` and the retired
  `claude-sonnet-4-5`), and lists GPT-6 models. A model you configured is not changed:
  if it is retired, choose another with `rfx llm config`.
- **`rfx ask` works with current models.** It sent `max_tokens` and `temperature` to
  GPT-6 and o-series models, and `temperature` to Claude: they answer HTTP 400. It also
  read the first block of a Claude answer, which is empty when the model thinks first.
  It now sends the request Pulse sends. An answer that the token limit cut is asked for
  once more with 4 times the limit (Pulse: was 2 times).
- **Library:** `LlmProvider::complete` has a body and `complete_request` and `model` are
  required; `default_model` is gone (use `providers::default_model_for`).
- **Inputs that a mode accepted and ignored.** `tests/input_effects.rs` now tries every
  argument and flag of 37 modes of the search and graph commands and of `/query`: each
  changes the answer, is refused, or has a written reason.
  - A symbol search with `ignore_case` (`-i --symbols`) finds a name in any case:
    `realmid` finds `RealmId`. It answered 0 results, trusted.
  - `search_ast` / `rfx query --ast` with `file` searches only the files it names. It
    answered from every file. `--ast --json` reads `--context` and `--dependencies`.
  - `rfx refs X --tests --count` counts the uses in tests (it counted every use), and
    `rfx refs X --at FILE:LINE --tests --count` prints the number of tests (it printed
    `null`).
  - A symbol search with `paths` (`--symbols --paths`) lists every file. It left out each
    file that names the symbol in a comment before its definition.
  - A symbol search over lock, generated or text files says that they have no symbols.
    It answered a plain zero, and its hint named `include_generated`, which does not help.
  - `rfx query -C N` without `--json` says that context lines are only in the JSON answer.
  - An AST search stops at its time limit: `--timeout` (30 seconds by default), and 60
    seconds in MCP `search_ast`. It had none: a pattern that pairs siblings ran for
    minutes over a file of 1,500 functions. A search over a large tree that takes longer
    now needs `--timeout N` (0: no limit).
- **A zero for a language the index leaves out says so.** After `rfx index --languages
  rust` (or with `languages` in `.reflex/config.toml`), a search for Python code, by
  `lang`, `file` or `glob`, answered 0 with `can_trust_results: true` and no word that
  Python is not indexed. It now carries a `hint` and `excluded_reason: "not_indexed"`.
- **`find_references` and `rfx refs` follow `file`, `include_locks` and
  `include_generated`** (`--file`, `--include-locks`, `--include-generated`). They
  accepted the three and ignored them: `rfx refs X --file util` listed the uses in
  every file.
- **An AST search with `--no-update` warns only when files changed.** `rfx query --ast
  --no-update` warned after a `git checkout -b` or a commit of indexed content, on a
  fresh index. Without git it did not warn when a file had changed.
- **An update in a repository with no commit reads only what changed.** It ran a full
  index each time, and logged a git error.
- **A count says how many files match, and why an index is stale, in both front ends.**
  MCP `mode: "count"` left out `files` for a symbol search (`symbols: true` or `kind`);
  `rfx query --count --json` left out `warning` on a stale index and
  `excluded_by_default` on a zero. `--offset` no longer lowers an AST count
  (`--ast --count`): a count has no page.
- **`rfx query --paths --json` says why an index is stale and why a zero is zero**
  (`warning`, `excluded_reason`, `excluded_by_default`), as MCP `paths: true` and
  `rfx serve` `/query?paths=true` do. One function now builds the three answers.
- **Ruby `require_relative` reaches its file in an app.** It reached its file only in a
  gem (a `.gemspec`). An app with only a `Gemfile`, as Rails has, got no edge for any
  `require_relative`, so `rfx deps` and `analyze` saw no imports between its files.
- **A PHP group `use` with a trailing comma gives no extra row.** `use App\{A, B,};`
  also gave a row `App\` that reached no file.

## [2.8.4] - 2026-12-16

### Changed

- **`rfx stats --json` and MCP `index_project` name languages in lowercase**
  (`"rust"`, `"csharp"`), as the `language` field of every result and `rfx serve`
  `/stats` and `POST /index` do. They wrote `"Rust"`, `"CSharp"`. A script that reads
  `files_by_language["Rust"]` must read `["rust"]`. The text output is unchanged.
- **`rfx serve` `/stats` carries `status` and `can_trust_results`** (and `warning`
  when stale): the freshness contract, as `rfx stats --json` does. Its answer is now
  that answer, field for field. The CLI, MCP and serve add these fields with one
  function (`mcp::add_freshness_fields`).

### Fixed

- **MCP `index_project` and `rfx serve` `POST /index` save their `languages`, as `rfx
  index --languages` does.** They indexed the languages for one run, so the next
  automatic update indexed the saved set (or every language) again. Each front end now
  saves the languages a run is given. Without `languages` (absent or `[]`), the two
  servers index the saved languages and keep them: `index_project {}` is how an agent
  refreshes the index under `rfx mcp --no-update`, and a refresh must not widen a
  `--languages rust` index. `rfx index` without `--languages` still indexes every
  language and clears them. A forced run (`force: true`, and the MCP rebuild of a
  corrupted cache) keeps them too: it lost them with `meta.db`.
- **After `rfx index --languages`, a file of another language no longer makes the
  index stale for good.** The freshness check judged the tree by
  `.reflex/config.toml` alone, so with `--languages rust` every Python file outside
  git, and every new or edited one inside it, was a file the index lacked; the
  automatic update indexes Rust only, so every answer stayed `stale` with
  `can_trust_results: false`. The check now expects the saved languages, the file set
  every index run indexes.
- **`rfx stats`, `/stats` and `analyze` islands count the files in a repository with
  no commit.** `stats()` counted the rows of the branch git named, and the index files
  its rows under `_default` when git names no commit: `total_files` was 0 (with
  `files_by_language` counting every file), and the island size limit (half the files)
  let no island through, in `rfx analyze --islands` and MCP `analyze`. The same 0 came
  after the first commit, or `git checkout -b` on the same tree, while the index was
  fresh. It now counts the files the index holds, whatever branch git is on, without
  running git. `rfx stats` names the branch of a repository with no commit (`main (no
  commit yet)`; it logged a git error), and its per-branch warnings ("Branch not
  indexed", "Index commit mismatch") are replaced by the freshness verdict's reason
  when the index is stale.
- **A Rust `mod x;` reaches the file rustc reads.** In a file that is neither a
  `mod.rs` nor a crate root, `mod tests;` in `fs/file.rs` is `fs/file/tests.rs`; the
  resolver looked beside the file, so it reached no file or the sibling module
  `fs/tests.rs` in `rfx deps`, `--reverse`, `analyze` and `get_dependencies`. A `mod`
  in an inline module (`mod support { mod io; }`) is in that module's directory, and
  `#[path = "windows/sys.rs"]` names its file: the row says which (`support::io`,
  `windows/sys.rs`). `self::x` in `a.rs` looks in `a/` first. On tokio every `mod`
  row now reaches its file (281 of 281, was 207); one that reached the wrong file
  moved (`runtime/tests/loom_multi_thread.rs`'s `mod queue;`). A `mod` inside a
  macro call (`cfg_time! { mod x; }`) still has no row.
- **A Python package is the project's when its config names it under
  `[tool.poetry]`, or only inside `if __name__ == "__main__":`.** rich's package was
  read as `__main__` (the first `setup.py` line with `name` and `=`), so its 427
  `rich.*` imports were external. `setup.py` gives only a `name=` argument and
  `__main__` is never a package. A directory with an `__init__.py` beside a config
  file, or in its `src/`, is also a package of that project, whatever the
  distribution is called: click's 135 `click.*` imports (`src/click/`) reached no
  file. A distribution's `-` is read as `_`. rich: 70 external imports (was 498);
  click: every internal import reaches a file. An index built before these fixes is
  rebuilt by the next command.

## [2.8.3] - 2026-12-15

### Changed

- **`rfx query` and `rfx serve` `/query` give 200 results by default, as MCP does.**
  They stopped at 100, MCP `search_code` at 200, so an agent on the `reflex` plugin
  (the CLI) got half the page an MCP agent got. One constant, `query::DEFAULT_PAGE`,
  now sets the page of `rfx query`, `/query`, `search_code`, `find_references` and
  `search_ast` (which also stopped at 100). `--limit`, `--all` and `--paths` are
  unchanged.

### Fixed

- **A Rust path to an item of the crate root reaches the crate root.** `use
  crate::Stream;` (and `use crate::{Iter, Stream};`), where `lib.rs` declares or
  re-exports `Stream`, was internal and reached no file in `rfx deps`, MCP
  `get_dependencies`, `analyze` and the search `dependencies` attachments: the
  resolver tried `src/Stream.rs` and stopped. It now takes the most specific module
  file the path names, else the root (`lib.rs`, else `main.rs`). The root is the
  nearest directory above the file with a `lib.rs` or `main.rs` within its package, so
  a binary at `crates/core/main.rs` (ripgrep) is the root of `crates/core/`; its
  `crate::flags::...` paths looked under a `src/` that does not exist. Each file
  directly in `src/bin/`, `tests/`, `examples/` or `benches/` is a root of its own
  with its modules beside it (Cargo's targets): `crate::` there looked under `src/`. A path into the
  importing file (`use super::thing;` in `thing.rs`'s `mod tests`) no longer reaches
  that file itself. `use super::Item;` still reaches no file: the same line in a
  `mod tests { }` names the importing file, and the row cannot tell which it is.
- **A Rust group's names that are submodules reach their files.** `use
  crate::parsers::{rust, python};` reached `parsers/mod.rs` only; it now also reaches
  `parsers/rust.rs` and `parsers/python.rs` (or `rust/mod.rs`), as Python's `from pkg
  import tools` reaches `pkg/tools.py`, in `rfx deps`, `--reverse`, `analyze` and
  `get_dependencies`. A 2018-style `a.rs` keeps them in `a/`. `self` and names that are
  items add nothing. A submodule added or deleted later moves the edge without
  extracting the importer again.
- **Every Python standard library module is stdlib.** `import inspect`, `getpass`,
  `types`, `importlib`, `tomllib` and most of the 297 modules of
  `sys.stdlib_module_names` were external: the list had 57 (written twice). It is now
  CPython 3.14's, plus the modules 3.12 and 3.13 removed (`distutils`, `imp`,
  `asyncore`, ...). A workspace package with a stdlib name is still internal. An index
  built before these fixes is rebuilt by the next command.

## [2.8.2] - 2026-12-14

### Fixed

- **MCP `analyze` numbers islands across pages.** With `kind: "islands"` and an
  `offset`, every page started again at `island_id: 1`; `rfx analyze --islands`
  counted from the first page. Both now give page 2 of 2-island pages ids 3 and 4.
  Found by the new front-end table (`src/front_ends.rs`), which sends each request
  to the CLI, MCP and `rfx serve` and compares the answers.

- **An empty `rfx analyze --json` page has the keys of a full one.** With no result,
  an offset past the end or `--limit 0`, `pagination` left out `limit`. With no
  result, `offset` was 0 whatever `--offset` said. With `--islands --limit 0`, `total` was 0.
  It now matches MCP's `analyze`: `total`, `count`, `offset`, `limit`, `has_more`.

- **`--at` on a C++ function no longer takes a C file's call of its own function.** A
  `.c` file that defines `target()` (or declares it `static`) calls that one, but the
  C++ binder judged it by the C++ rule (same namespace and arity: one function): the
  call was a sure use of the C++ `target()`, or a possible one when `static`. Now it is
  left out. A C file that only declares or calls `target` is still a use (an
  `extern "C"` C++ function). `rfx refs X --at`, MCP `find_references` with `at`, and
  the `tests` walk.

- **A wide letter next to a name is part of the name in `--at` and the tests walk.**
  The binders read the char next to a match by byte, so every byte of `中` or `é` was
  an edge: C and C++ `--at` took `中target()` and `target中()` as calls of `target`
  (with `contains`, which hands them those lines), and a C# `class 中X` declared `X`.
  Every binder now reads the edge by char (`bind::word`), as a whole-identifier search
  does; Zig (ASCII names), PHP and Ruby (every byte past 0x7F is a name byte) keep
  their own rule.

- **A Rust `use` with a group of paths reaches each module it names.** `use
  crate::{a::b, c::d};` (on one line or several, nested groups and `self::` /
  `super::` included) was one row `crate` with the symbols `["a::b", "c::d"]`,
  external and reaching no file: neither `a.rs` nor `c.rs` had the edge in `rfx deps`,
  MCP `get_dependencies`, `analyze` and the search `dependencies` attachments. A group
  now gives the rows of the `use` lines it stands for, each with the line of its path:
  `crate::a::b` and `crate::c::d`; `use crate::{a::{b, c}, d};` gives `crate::a` with
  the symbols `b`, `c`, and `crate::d`. The names a group lists under a module are
  still that row's symbols (`use std::collections::{HashMap, HashSet};`). The row `std`
  of `use std::{io, fs};` is now stdlib, not external, and a `pub(crate)` or
  `pub(super)` use no longer has the whole declaration as its path.
- **`import numpy as np` is an import of `numpy`.** A Python `import` of an aliased
  module (`import os.path as osp`, the `a` of `import a as b, c`) had no row in `rfx
  deps` and `get_dependencies`, nor an edge. It now has one, with the line of its
  name, like the other modules of an `import`.
- **A Zig `@import(` whose path is on the next line is an import.** `zig fmt` writes
  `@import(` and the path on separate lines when the call ends with a comma, and Zig
  imports were read line by line: that import had no row. It now has the line of its
  path, as Go and Python imports do. A second `@import` on one line has its row too.
- **A Go import path in backquotes is an import.** ``import `fmt` `` (a raw string,
  alone or in a group) had no row; it now reads as `"fmt"` does. An index built before
  these four fixes is rebuilt by the next command (other parser code).

## [2.8.1] - 2026-12-13

### Fixed

- **Each import of a grouped Go `import ( ... )` has its own line.** All of a block's
  imports had the line of `import (`, in `rfx deps --json`, MCP `get_dependencies` and
  the search `dependencies` attachments; each now has the line of its path (`import f
  "fmt"`, `_ "x"` and `. "x"` included). A Python `import os, \` continued on the next
  line gave the second module the line of `import` too.
- **An index built by other parser code is updated by the next command.** The freshness
  check compared only files, so a parser fix such as the one above reached an existing
  index only once a file changed or `rfx index` ran: until then the old rows were
  answered as `fresh`. An index whose import, export and symbol rows other parser code
  wrote is now `stale` ("The index was built by other parser code …"), and the
  automatic update rebuilds it. The first command after upgrading rebuilds the index
  once.
- **Python code indented to column 256 or more is read.** tree-sitter-python's scanner
  saves each indentation width in one byte, so a block that deep read as unindented and
  the whole file parsed as one error: a use in it had no caller (`in`), `--at` did not
  find it, and its function was no symbol. 4-space code gets there 64 blocks deep,
  tab-indented code 32 (CPython accepts 99). Reflex now hands the grammar the file with
  each indentation width renumbered in the same bytes (form feeds, then tabs and
  spaces), so every byte offset, line and column stays the file's own. A file with
  more than 256 indentation widths is still read as one error.
- **`rfx refs X --at FILE:LINE` on a C++ definition reads only C and C++ files.** The
  C++ binder parsed every file whose lines name `X` with the C++ grammar, whatever its
  language. It took lines of other languages for uses (nghttp2's `FieldStore::header`
  listed 30 lines of its Go integration tests as possible uses), and tree-sitter-cpp's
  error recovery is quadratic on some text: next to a JavaScript file of 20,000 nested
  `() =>`, `--at` on the C++ file took over 150 s; it takes 0.2 s. Lines in other
  languages are now among the ones that name other items. The Python, Go, Zig and C
  binders read only their own files already; each binder's file loader now refuses the
  others too. On 120 definitions in C, C++, Python, Go and Zig (`--at` and `--tests`,
  240 answers), the other 238 answers are byte-identical.
- **`rfx refs X --at FILE:LINE --tests` gives the same answer on every run.** Each
  target of a Rust package is a crate with its own root (ripgrep: `src/` for `build.rs`
  and `tests/`, `crates/core/` for the `rg` binary), and a `crate::` path was read under
  the root of whichever of the package's files came first in hash order. So a call could
  be placed in one run and not in the next: ripgrep's `is_empty --tests` listed
  `parse_low`'s `config_args.is_empty()` among the possible uses in 4 of 10 runs (2.7.0
  as well), since `crate::flags::config::args()` was looked for under `src/`. The
  module is now looked for under each root of the crate, in path order. Three more
  choices followed hash order and now go by path: the struct a field is read from when
  no file is known to declare it (Rust), the method whose variants a guard such as
  `kind.requires_stats()` needs (the `unset` check), and the cut functions tried when a
  call through an interface or base type is judged (C#, PHP, Ruby). MCP
  `find_references` with `at` and `tests` runs the same walk.

### Performance

- **`rfx mcp` counts the indexes of the parsed files it keeps.** The cache of parsed
  files (`find_references` names each use's caller from them) was capped at 2 MiB of
  source text, about 68 MiB of trees, but a kept tree that later calls climb a lot gets
  an index of its parents and siblings (2.8.0, 48 bytes a node) that the cap did not
  count: 4–7 MiB more in measured sessions on tokio, up to ~32 MiB if every kept tree
  got one. Each kept file now counts its tree (34 bytes a byte of text) and the index it
  may get from the moment it is kept, under a 92 MiB cap: a session keeps about the
  same files as before, and memory stays under the cap whatever gets indexed. Peak RSS
  and the speed of repeated calls are unchanged (tokio, 800 calls on 40 names: 113 MiB,
  0.52–0.55 s per 40 calls).

## [2.8.0] - 2026-12-13

### Changed

- **Every answer that reads the index now says whether to trust it
  (`can_trust_results`).** The list answers were bare arrays with no place for it, so a
  stale import list read the same as a fresh one. They are now objects with `status`,
  `can_trust_results` (and `warning` when stale):
  - MCP `get_dependencies`: `[{path, line, ...}]` → `{dependencies: [...]}`; with
    `reverse: true`, `[path, ...]` → `{dependents: [...]}`; with `depth: N`,
    `[{path, depth}]` → `{dependencies: [...]}`. The old names `get_dependents` and
    `get_transitive_deps` answer the same, with their deprecation warning in
    `warnings` (it was a second content block).
  - MCP `search_ast`: `[{path, kind, symbol, span, preview}]` → `{results: [...]}`.
  - `rfx deps --json` (every form): the same `{dependencies}` / `{dependents}` objects.
  - `rfx query --paths --json`: `[path, ...]` → `{paths, total_files}` (+ `has_more`),
    the MCP `search_code` `paths: true` answer; the pattern rewrite warning and the
    zero-result hint move from stderr into `warnings` / `hint`.
- **`rfx deps --json` and MCP `get_dependencies` answer the same entries.** For direct
  imports they differed, and the MCP answer lacked the internal/external/stdlib its
  description promised. Both now give, per import, the import as written, its line,
  `import_type`, and the project files it reaches; a field with nothing to say is left
  out:
  - CLI before: `{path: <as written>, import_type, line, symbols: null}` (no target file).
  - MCP before: `{path: <the resolved file, else as written>, line, symbols?,
    resolved_paths?}` (`resolved_paths` only for package imports, no `import_type`).
  - Both now: `{path: <as written>, line, import_type, resolved_paths?, symbols?}`,
    e.g. `{"path": "crate::util::helper", "line": 4, "import_type": "internal",
    "resolved_paths": ["src/util.rs"]}`; a Go package import lists every file of the
    package; external and stdlib imports have no `resolved_paths`.
  - `rfx deps --json` (every form) now runs the MCP tool itself, so it also carries the
    tool's `warnings` (a suffix-path note, low import resolution). The text formats are
    unchanged.
  - The search `dependencies` attachments (`list_locations` / `search_code` with
    `dependencies: true`, `rfx query --dependencies --json`) use the same entries.

### Performance

- **`rfx refs X --at FILE:LINE` (and `--tests`) no longer slows down on deeply nested
  code.** Every step to a parent or a sibling in the syntax tree walked down from the
  root (tree-sitter's `Node::parent`), so the time grew with the depth squared: a call
  nested 4,000 deep took up to 66 s per file (release; Rust 66 s, C++ 12 s, C# 4 s). A
  tree that is climbed a lot now gets an index of its parents and siblings, built once
  (48 bytes a node), and each step reads it: 15–45 ms at depth 4,000, 0.06–0.23 s at
  20,000, in every language. The answers are the same. On real code the tests walk is
  as fast as before in Rust, Go, Python, TypeScript, C, Ruby and Zig, and 17–30 %
  faster in Java, C#, Kotlin and C++ (jsoup, 20 walks: 94 → 66 s); the biggest walks
  peak 12–27 MiB higher. `clippy.toml` now refuses `Node::parent`, the sibling calls and
  `Parser::parse` outside `src/bind/up.rs`, so a new climb cannot bring the slow call
  back.

### Fixed

- **The remaining JSON answers without `can_trust_results` carry it.**
  `check_index_status` with no index answered `{status: "missing", action_required}`;
  it now adds `can_trust_results: false`. `rfx query --ast --count --json` answered
  `{count}` and `rfx analyze --circular|--hotspots|--unused|--islands --count --json`
  answered `{count}`; both now add `status` and `can_trust_results`. `rfx list-files
  --json` (`{files, total}`), `rfx stats --json` (`{total_files, index_size_bytes, ...}`)
  and `rfx context --json` (`{project_type, structure, ...}`) add `status`,
  `can_trust_results` and, when stale, `warning`; so do `rfx deps --json` and
  `rfx analyze --json`, which had no `warning`.
- **`rfx watch` ignores what the index ignores.** A change under a gitignored directory
  (`target/`, `node_modules/`), a file an ignore pattern names, a dot-directory, `.git/`
  or `.reflex/` started an update; Reflex's own writes to `.reflex/` started the next one,
  so the watcher never went quiet. A changed path now reaches the indexer only when the
  index walk reaches it (`.gitignore`, `.ignore`, `[index] exclude`, `[index] hidden`),
  and a deleted one only when the index holds it. An edit to an ignore file or to
  `.reflex/config.toml` still starts the full run it needs. A steady stream of ignored
  events no longer holds a pending update back.
- **`rfx watch` updates both paths of a rename.** It read only the first path of each
  event, and dropped a directory's new name: after `mv src/sub src/moved` the files under
  `src/moved/` were left out of the index until the next `rfx index`.

## [2.7.0] - 2026-12-12

### Added

- **`docs/environment.md` lists every environment variable Reflex reads**, with what
  each does: settings, `rfx ask` keys, benchmark arms, diagnostics and the standard
  variables. Five settings were in no doc before: `REFLEX_ALLOW_SCHEMA_REBUILD`,
  `REFLEX_SQLITE_JOURNAL`, `REFLEX_LLM_TIMEOUT_SECONDS`, `REFLEX_HOME` and
  `REFLEX_BIND_DEBUG`. The page is generated from the one table the code reads them
  through.

### Changed

- **A bad value in a Reflex environment variable stops the command, with the valid
  values.** `REFLEX_SYMBOL_THREADS=abc`, `REFLEX_MCP_GROUPED=flase` or
  `REFLEX_SQLITE_JOURNAL=wall` used to fall back to the default without a word (the
  journal mode went into SQLite's pragma as written). Now every `rfx` command, `rfx mcp`
  included, refuses to start and names each bad variable, what it accepts and the
  nearest valid word. An empty value counts as unset. On/off variables accept `1`/`0`,
  `true`/`false`, `on`/`off` and `yes`/`no`; `REFLEX_ALLOW_SCHEMA_REBUILD` is now one of
  them (any value turned it on). `NO_COLOR` set to an empty string no longer turns colour
  off, as no-color.org says.
- **`find_references` over MCP no longer parses a file it parsed before.** Naming the
  caller of each use takes one tree-sitter parse per file (1.2 ms for a 16 KB Rust
  file). `rfx mcp` now keeps the trees, keyed by the file's bytes, so an edited file is
  parsed again and the answer is the same as before. Synthetic shape
  `mcp/find_references` (one use in one file): 10.15 → 8.28 ms median (12 alternating
  runs each, load 16–18, 2026-12-12); the other shapes are unchanged. Rust, Go, Python,
  Ruby, TypeScript, JavaScript, C, C++ and Zig; at most 2 MiB of source (about 70 MiB of
  trees), least recently used out first. The CLI does not keep them.

### Performance

- **`rfx analyze` reads the import graph once: 4.5 s → 0.73 s on Kubernetes.** The
  summary ran cycles, hotspots, unused files and islands, and each one read the
  ~420,000-edge `import_edges` view again. Unused files also opened one database
  connection per imported file (8,515) to follow barrel re-exports. Now the edges and
  the re-exports are read once and every analysis works on that copy. The MCP `analyze`
  summary drops from 4.2 s to 0.71 s. `rfx snapshot diff` and `rfx ask`'s summary tool
  also read each graph once. Single analyses are faster too: `--unused` 1.77 s →
  0.57 s, `--islands` 1.25 → 0.74 s, `--hotspots` 1.00 → 0.64 s. Every answer is
  byte-identical. Times are the median of 5 runs on a loaded 12-core machine, 2026-12-12.

### Fixed

- **`rfx refs` no longer hangs on deeply nested code.** Naming each use's caller
  climbed the syntax tree one parent at a time, and tree-sitter finds a parent by
  walking down from the root, so the time grew with the depth squared: a call nested
  20,000 deep took over 5 minutes, and `rfx mcp` answers one call at a time. It now
  takes 0.1–0.3 s at that depth in every language (debug build). `--at` still slows
  down on such input (debug build: up to 3 s at depth 1,000; see `.context/TODO.md`).
- **`rfx serve`: `glob` and `exclude` work.** Every value returned `400 … expected a
  sequence`. Give one pattern per parameter and repeat it for more
  (`glob=src/**&glob=docs/*.md`).
- **`rfx serve` refuses an unknown query parameter** with `400` `InvalidParams`, the
  nearest valid name and the full list. A typo (`langg=rust`) used to be ignored, and the
  answer was for a different question. `include_locks`, `include_generated` and
  `exclude_text` are now parameters (they were among the ignored names). A parameter
  other than `glob` / `exclude` given twice is refused too.
- **`rfx serve` `POST /index` takes every language name `lang` takes** (`csharp`,
  `ruby`, `kotlin`, `zig` were dropped) and refuses an unknown one with `400`; a list of
  only unknown names indexed every language. An unknown body key is refused.
- **`rfx serve` answers a bad regex with `400` `QuerySyntaxError` and a refused broad
  query with `400` `QueryTooBroad`** (both were `500` `IoError`); the broad-query message
  says to pass `force=true`.
- **Every `rfx serve` error is JSON.** A missing `q`, a non-numeric integer or a boolean
  other than `true`/`false` returned `text/plain`; a wrong method (`GET /index`) returned
  an empty `405`. Hints and warnings say `contains=true`, not the MCP `contains:true`.
- **`rfx serve` `/stats` and `POST /index` key languages in lowercase** (`rust`,
  `csharp`), like the `language` field of a result; they said `Rust`, `CSharp`.
- **MCP `index_project` and `rfx serve`'s `POST /index` start the background symbol
  pass**, as `rfx index` does. They indexed and stopped, so every symbol query
  (`--symbols`, `find_references`) parsed its candidate files on demand until the next
  `rfx index` or automatic update. Every front end now starts the pass through one
  function (`BackgroundIndexer::start`), which starts nothing outside the `rfx` binary.
  `POST /index` with `force` also keeps the languages the last `rfx index --languages`
  saved (it read them after clearing the cache), as `index_project` does.
- **`rfx refs --at … --tests` reads NUnit and MSTest setup hooks.** A function called
  only from a C# `[SetUp]` / `[TearDown]` (NUnit) or `[TestInitialize]` /
  `[TestCleanup]` (MSTest) method listed 0 tests; only xUnit's constructor was read. It
  now lists each test of the hook's class and of its subclasses. A once-per-class hook
  (`[OneTimeSetUp]`, `[ClassInitialize]`) lists no test, as Java's `@BeforeAll` does.
- **`rfx refs --at … --tests` reads RSpec `before` blocks.** A function called only
  from a `before` / `after` / `around` block (or a `describe` body) listed 0 tests; only
  a minitest class body was read. It now lists each test of that `describe` or
  `context`, nested groups included.
- **A bug in one MCP call no longer stops `rfx mcp`.** The server answers requests on
  one thread, so a panic in any tool ended it, and every later call in the session
  failed. The panic is now that call's error (`Reflex panicked on this call …`), and
  the next call is answered.
- **`rfx refs --at … --tests` reads a wide letter next to a Rust name as part of it.**
  When the walk asks whether a test sets a guard's setting, it read the text next to the
  name byte by byte. So `c.中stats = true` set `stats`, and `中let stats` was read as a
  `let`. It now reads chars, as a whole-identifier search does.

## [2.6.0] - 2026-12-11

### Changed

- **A mistake in `.reflex/config.toml` is an error.** An unknown section or key, a
  value of the wrong type, an unknown language or `mode`, and an invalid
  include/exclude/vendored pattern each loaded before, as a wider index:
  `languages = ["rsut"]` indexed every language, `mode = "allowlst"` used `tracked`,
  an invalid exclude pattern excluded nothing. `rfx index` now stops and names the key,
  the value and the likely fix (`unknown key [index] exlude (did you mean "exclude"?)`).
  A search over an index built before the mistake answers from it, `stale`, with the
  same text in `warnings`. Sections older templates wrote (`[search]`, `[semantic]`,
  `[performance] compression_level`) are still accepted. A syntax error names its line.
- **A mistake in the `[mcp]` section of `~/.reflex/config.toml` stops `rfx mcp`.** An
  unknown key, a value of the wrong type, an `extra_tools` name that is no tool, or a
  file that does not parse fell back to the defaults; a wrong type reset the whole
  section. The only word was a stderr line no MCP client shows. `rfx mcp` now exits
  with the reason before the handshake.
- **`docs/language-support.md` has a class hops column.** Python is the first language
  with it; the 10 other languages with methods are gaps (50 in all, was 40).

### Fixed

- **`rfx refs --tests` no longer fails on a wide character in a guard.** A guard
  with a `…`, an emoji or a CJK character in it could make the tests walk cut text
  inside the character and panic, and the whole `find_references` call failed. Three more such cuts were found and fixed, and every
  text cut in the walk and the binders now goes through one function that cannot
  panic.
- **A tsconfig path alias resolves the way TypeScript resolves it.** When two aliases
  matched one import (`@/*` and `@/components/*` for `@/components/Button`), the first
  one in HashMap order won: the dependency graph changed from one index build to the
  next (one project gave 5 different graphs in 12 builds). The alias with the longest
  prefix now wins, and an exact alias wins over a `*` one. The prefix keeps its `/`:
  `@/*` no longer claims scoped packages such as `@tanstack/query`, which were
  classified as internal imports.
- **The same command prints the same bytes.** These printed in an order that changed
  with each run: `rfx context` (config file groups), `rfx pulse map` (hotspot lines),
  and the `rfx refs --tests` walk, which read callers in HashMap order.
  `rfx query --count --json` no longer prints `timing_ms`; with `--timing` it carries
  the `timings` object, as the other JSON answers do.
- **The same tree gives the same answers on every machine.** The index walk listed
  each directory in the file system's order: creation order on xfs, hash order on
  ext4, name order on NTFS. File ids and every list in walk order followed it, so
  `rfx deps --reverse`, `rfx deps --depth`, `rfx analyze --unused` and ties in
  `rfx analyze --hotspots` came out in another order on another machine. Every walk
  and directory listing now sorts by name. The first command after the upgrade
  rebuilds the index once.
- **`rfx context --path` run in a subdirectory reads the path from there.** In
  `src/`, `rfx context --path cli` failed with "Path 'cli' does not exist in
  workspace": it was read from the index root, as `rfx refs --at` was before. A path
  that names nothing from the subdirectory is still read from the root. Every path
  argument of the commands that answer from the enclosing index is now listed in one
  table, and tests run each one from a subdirectory. The note those commands print
  reads "results and globs are relative to it".
- **An unknown symbol `kind` is refused everywhere.** MCP (`search_code`,
  `find_references`) and `rfx serve` searched for a kind that matches nothing and
  answered a confident zero for `kind: "functoin"`. They now refuse it with the list
  of kinds, as `rfx query --kind` did. The TUI uses the same names.
- **An MCP argument outside its listed values is refused.** `mode: "cnt"` ran list
  mode without a word. Every string argument whose schema lists its values (`mode`,
  `analyze` `kind`) is now checked: `mode must be one of list, count (got "cnt")
  (did you mean "count"?)`. A value that differs only in case is taken.
- **An invalid `glob` or `exclude` pattern is an error.** It was logged and skipped: an
  invalid exclude left out nothing, and an invalid glob beside a valid one was ignored.
- **A glob that matches no indexed path says so.** A zero result whose `glob` patterns
  match no indexed path (or whose `exclude` patterns leave out every one) carries a
  `hint` and `excluded_reason: "no_path_matches"`, with the anchoring rule
  (`src/**/*.rs` is anchored at the root; `**/src/**/*.rs` is not).
- **`rfx deps` and `get_dependencies` refuse a path outside the root, and name a
  suffix match.** A leading `../` was dropped and an absolute path was cut at its first
  `src`, `app` or `lib`, so a file outside the root answered as one inside it. A path
  that is not a file under the root is now an error. When only the end of a path
  matches (`mcp.rs` → `src/mcp.rs`), the CLI prints a note and MCP adds a warning.
- **Python: the tests walk goes on past methods no typed call reaches.** `rfx refs X
  --at FILE:LINE --tests` stopped at a method that only runs through its class:
  `Progress()` runs `__init__`, `rich_cast` fetches `__rich__` with `getattr`, `logging`
  calls a handler's `emit`. The walk now goes on from the code that makes the class, as
  it does for a Rust trait impl; `via` says so. On rich, the walk finds 0.94 of the
  tests that run a function (was 0.69); on click, 0.98 (was 0.83). Walks list more
  tests (median 18, was 9 on click) and take longer (slowest 4.6 s, was 2.3 s).
- **Python: an unpacked `NamedTuple` is typed.** `for text, style, control in segments`
  gives `style` the type of the tuple's second field, so `style.render(…)` binds.
- **Python: guard words leave out keywords and builtins** (`and`, `not`, `len`,
  `isinstance`). They no longer pick tests as likely.

## [2.5.0] - 2026-12-08

### Added

- **`docs/language-support.md`: what Reflex supports in each language.** One table
  (`src/parity.rs`) says, for every language: symbols, imports, `find_references`, and
  each construct the tests walk reads. It lists the 40 gaps and why each is open.
  Tests hold every cell to the code, so the page cannot go stale.

### Fixed

- **Kotlin top-level functions and Ruby top-level methods are symbols.** `--symbols`,
  `--kind` and the definition `find_references` starts from missed every Kotlin `fun`
  outside a class or object (extension functions too), and every Ruby `def` outside a
  class or module. The next `rfx index` extracts them again.
- **`rfx refs --help` and the tests-walk error named 6 languages.** Both `--at` and the
  walk work in 13 since 2.4.0. The error now takes its list from the language table,
  and the help points at `docs/language-support.md`.
- **`rfx deps` and `get_dependencies` find a path as it is typed.** `src\util.rs` on
  Windows, and `./src/x/../util.rs` anywhere, now find `src/util.rs`. Before, the lookup
  compared the text as given and answered "not found in index".
- **A project under a directory named `build`, `dist`, `venv` or `vendor` keeps its
  Python packages and Go modules.** The config walk skipped every `pyproject.toml`,
  `setup.py` or `go.mod` whose absolute path contained such a directory, including the
  directories above the index root. It now reads only the directories below the root.
- **One spelling for a path in the index.** Every path becomes text in
  `src/index_path.rs`: relative to the index root, `/` between parts, on every OS.
  Clippy refuses `Path::to_string_lossy` and `Path::to_str` elsewhere (`clippy.toml`),
  and a test refuses hand-written `\` → `/` rewrites. Each earlier Windows path fix
  added such a rewrite in the one place that missed it.
- **The index no longer shows up in `git status`.** Every index run (`rfx index`, a
  first build, a full automatic update) writes `.reflex/.gitignore` (`*`) if it is
  missing. A repository that does not ignore `.reflex/` itself then never lists the
  index files, and `git add -A` never commits them. An agent with the `reflex` plugin
  runs `rfx` in every repository it opens, so this is most of them. An index from an
  older version is rebuilt at its first command, so it gets the file too. An existing
  `.reflex/.gitignore` is left as it is. To share the project settings,
  `git add -f .reflex/config.toml` once.
- **Subagents get the `reflex` plugin's routing rules.** The SessionStart hook's text
  reaches the main agent only, so an Explore subagent searched with Grep unless the main
  agent's prompt named `rfx`. A new SubagentStart hook gives each subagent the same
  rules. On ripgrep ("every call of `search_path`", Sonnet 5.5, 2026-12-06), the Explore
  subagent used `rfx` in 2 of 2 sessions with the hook and in 0 of 2 without it (Grep
  only). All four found the same 7 call sites, at the same cost.

### Performance

- **`find_references` and `rfx refs` name each use's caller 2–4× faster on a common
  name.** 2.4.0 parsed every file that holds a use, one file after another. On tokio,
  that made a call 2–8× slower than the search itself (`poll_read`, 101 uses in 54
  files: 173 ms). Now the files are parsed in parallel (Rust, Go, TypeScript,
  JavaScript, Python, Ruby, C, C++, Zig). For this, Rust no longer opens expression
  macros (`assert_eq!(…)`), which cost up to 8 more parses per file and do not change
  the caller. `poll_read`: 173 → 41 ms. The answers are the same: 620 names on 11
  repositories, and 24 tests walks, compared with 2.4.0 (2026-12-04).

### Changed

- **MCP agents can find the callers of one function and the tests that run it.**
  `find_references` now lists its `at` and `tests` parameters, and the server
  instructions say when to use them: the same two rules the `reflex` plugin gives CLI
  agents. Before, both were accepted but unlisted, and MCP agents never used them. On
  Rust "which tests run X" questions (Sonnet 5.5, 9 sessions per arm, 2026-12-07), MCP
  agents cost 0.80× as much as Grep agents and scored 0.948 against 0.915. With the
  old surface they cost 1.05× and scored 0.868. `tools/list` grows from 5,938 to 6,209
  bytes; sessions that do not use the walk cost the same as before.
- **An MCP tests walk comes back as text.** `find_references` with `at` and
  `tests: true` returns the walk as the text `rfx refs X --at … --tests` prints (in
  `walk`), beside `status`, `can_trust_results`, `has_more` and `test_count`. The JSON
  walk was 2–4× larger, and Claude Code refused answers over about 50,000 characters
  (saved to a file instead). `rfx refs --json` still prints the JSON.

### Security

- **serde_json 1.0.154 → 1.0.157** (RUSTSEC-2026-0649, RUSTSEC-2026-0650,
  RUSTSEC-2026-0659). The release binaries are built with the fixed version.

## [2.4.0] - 2026-12-02

### Added

- **`rfx mcp` and `rfx serve` say at startup which version wrote the index.** One stderr
  line (Claude Code keeps it in its MCP logs), for example
  `reflex-mcp index: root=/repo writer=2.2.0 (89acce5) binary=2.3.1 -> reflex 2.2.0 is
  older; rebuilt for reflex 2.3.1 at the first update`. When the index is newer than the
  binary (an `rfx` left behind on PATH), the line starts with `WARNING` and says to
  upgrade the binary or run `rfx index`.
- **Claude Code plugins.** The repository is a plugin marketplace
  (`.claude-plugin/marketplace.json`) with two plugins; install one:
  - `reflex`: a skill that teaches the agent the `rfx` CLI through Bash, and a
    SessionStart hook that adds the routing rules (965 chars) when `rfx` is on PATH.
    No MCP server (its instructions and schemas are ~7.8K chars on every call). The
    skill alone did not fire: Sonnet 5.5 used Grep for 12 of 12 searches; with the
    hook, `rfx` for 13 of 13.
  - `reflex-mcp`: the `rfx mcp` server.

  Both need `rfx` on `PATH` (`npm install -g reflex-search`). `cargo release` bumps
  their versions with the crate.
- **`rfx refs <name>` and `rfx locations <pattern>`** (alias `rfx loc`): the MCP tools
  `find_references` and `list_locations` on the CLI, for agents that search through a
  shell. `rfx refs` prints the definition and every use in code, without the lines
  where the name is only in a comment or a string. `rfx locations` prints every
  matching line, grouped by file (`src/a.rs:4,128,193`; `--preview` adds the text).
  `--json` prints the MCP answer exactly.
- **`rfx refs X --at path:line`** (MCP: `find_references` with `at`): only the uses of
  the Rust function or method defined at that line, when other items share its name.
  tokio has three `waker_ref` functions; `rfx refs waker_ref` lists every use of the
  name. With `--at`, each line is bound by Rust's name rules read from the syntax tree
  (imports, `Self::` / `Type::` / `module::` paths, locals, the receiver's written
  type, `std` and dependency types). Each use names its caller (`[in f]`); lines the
  rules cannot decide are listed apart as possible. On compiler answer keys, the uses
  found match the compiler's at F1 0.95 on two sets of unseen names (0.66 and 0.73 without `--at`).
- **`rfx refs X` shows each use's caller** (`[in f]`; JSON `in`) in Rust, and, when
  several functions share the name, lists them all (`definitions`) with a hint to pass
  `--at` (MCP: `at`). Definitions inside item-level macros (`cfg_rt! { … }`) count too.
  A use inside a `macro_rules!` body shows `[in macro_rules! name]`.
- **`rfx refs X --at path:line --tests`: the tests that run a function, in one call**
  (MCP: `find_references` with `at` and `tests: true`). The walk follows the callers up
  to the test functions. It groups the tests by the function they call, with the chain
  (`test -> … -> X`) and the guard of each call (`if`, `match` arms, early exits). It
  leaves out the tests that never turn on a setting that every path's guard needs
  (`left out:`; JSON `unset`). It follows trait methods and `str::parse` to `from_str`,
  and walks test helpers past hub functions. `#[rstest]` functions are tests. Past 50
  tests it marks the `likely` ones: the test names the function, its type or a guard
  word. The text then names only the likely tests; `--json` has every test. Without
  `--at`, `--tests` keeps only the uses inside tests (`[in test f:LINE]`). On Rust
  answer keys from `cargo test` runs, the walk finds 0.989 of the tests that run the
  function. Sonnet 5.5 answered "which tests run X?" at 0.941 accuracy (grep 0.902),
  at 0.68× grep's cost.
- **`--at`, callers and the tests walk beyond Rust.** `rfx refs X` names each use's
  caller (`[in f]`, `[in test f]`) and `--tests` keeps the uses inside tests, in every
  language with a grammar except Swift, Vue and Svelte. `--at path:line` and
  `--at … --tests` (the walk up to the tests) work in Go, TypeScript, JavaScript,
  Python, Java, Kotlin, C#, PHP, Ruby, C, C++ and Zig. Java reads the declared types: overloads by argument types, a call
  on a base type that the method overrides, constructors, and JUnit `@BeforeEach`
  hooks, which run for each test of their class. On jsoup (Java), `--at` matches
  javac's call sites at F1 0.989 on unseen names (0.885 without), and the walk finds
  0.979 of the tests that run the method. Kotlin also infers the types Kotlin code
  leaves out (`val x = f()`, lambda parameters, `it`, smart casts), and picks
  extensions by their receiver and overloads by named, default, `vararg` and trailing
  lambda arguments. On kotlinpoet, `--at` matches the compiler's call sites at F1 0.995
  on unseen names (0.604 without), and the walk finds 0.972 of the tests that run the
  function. C# reads `using` lines, `var`, properties, `out var`, dotted type names
  (through a `using` alias too), collection initializers (a call to `Add`), extension methods by
  their receiver, overloads by named, `params` and optional arguments, and calls
  through an interface the method implements; an xUnit test class's constructor runs
  for each of its tests. The walk follows a call through an interface only for the
  tests that can build a type inheriting the method: one a constructor creates, or one
  the test (or its class setup, or a function above the call) names. On YamlDotNet, `--at` matches Roslyn's call sites at F1 0.970
  on unseen names (0.527 without), and the walk finds 0.960 of the tests that run the
  method. PHP reads `use` lines, declared and PHPDoc types (`@param`, `@var`,
  `@return`, generics such as `array<string, Foo>`), `new`, `instanceof`, `foreach`
  elements, traits, and calls through an interface or base class the method overrides;
  PHPUnit `setUp` runs for each test of its class, and the walk follows string
  callables (`[$this, 'onEvent']`). A heredoc is read as a string. On league/commonmark,
  `--at` matches PHPStan's call sites at F1 0.980 on unseen names (0.727 without), and
  the walk finds 0.994 of the tests that run the method. Ruby, which writes no types,
  types a receiver from what the code assigns (`Foo.new`, `@x = …` in the class and its
  ancestors, what a method returns) and from a name that matches a constant
  (`parse_context` is a `ParseContext`); it follows reopened classes, `include` /
  `prepend` / `extend`, `class << self`, `attr_*`, `alias_method` and `define_method`.
  An untyped call is the method's when no other definition and no core class has the
  name. The walk follows a test's string that names the method (a filter named in a
  Liquid template), `X.instance_methods(false)` + `send`, minitest `setup`, and `X.new`
  to `initialize`; a call through a base class only for the tests that name a class
  that runs it, or the key a registry keeps it under (`'cycle' => Cycle`). On
  Shopify/liquid, `--at` matches a traced run's call sites at F1 0.901 on unseen names
  (0.714 without; recall 0.907), and the walk finds 0.916 of the tests that run the
  method. C follows linkage: a `static` function is its file's own, an external one is
  every file's that does not define or declare its own; a field, a parameter or local
  of the same name, or a macro named the same is not a use, and a `#define` body that
  calls it is. The walk reads C's guards, `switch … case` among them, and takes a
  `test_…` function in test code (munit, Unity, CMocka) as a test. On nghttp2, `--at`
  matches clang's call sites at F1 1.000 on unseen names (0.994 without: its names are
  unique), and the walk finds 0.982 of the tests that run the function. C++ binds a
  name as the compiler looks it up, without a build: classes by qualified name and
  enclosing namespace; receivers typed through locals, fields, `auto`, range-`for`,
  `new`, casts, smart pointers and `std` containers; using-declarations and
  argument-dependent lookup. Constructors count in `new K(…)`, `K x(…)`, `K{…}`,
  `make_unique<K>` and initializer lists, and `--at` on a class line means every
  construction. A `.h` is C++ when its code is, and a gtest is `Suite.Name`. On
  leveldb, `--at` matches clang's call sites at F1 0.951 on unseen names (0.782
  without), and the walk finds 0.952 of the tests that run the function. Zig resolves
  `@import`, `build.zig` modules, comptime generics (`fn … type`), `std` containers,
  captures and tagged unions. The walk follows function values into `std` vtables and
  interface fields, and stops at calls in container constants, which run at compile
  time. On zigimg, `--at` matches the test binary's call sites (DWARF) at F1 0.952 on
  unseen names (0.630 without), and the walk finds 0.990 of the tests that run the
  function.
- **A tests walk past 50 tests says to check it before listing it** (`check before you
  list:`; JSON `check`). The walk checks only the settings a guard needs, not what each
  test feeds in, so a guard that reads the input (the Markdown a parser gets) holds for
  some tests only. Sonnet 5.5 copied such 104–315-test lists whole in 7 of 96 PHP
  answers and 10 of 96 C# answers; with the line, in 0 of 96 and 1 of 84, and its
  accuracy rose above grep's on PHP (0.976 vs 0.926), C# (0.971 vs 0.948) and Rust
  (0.983 vs 0.931).
- **`rfx refs X --at` lists the lines it leaves out**, with their text, under
  `left out (these name another item called X)` (JSON `left_out`). Agents ran a second
  search on every question to see them.
- **`REFLEX_MCP_TOOL_PREFIX`** sets the tool prefix that the server's ToolSearch
  instruction names (default `mcp__reflex__`). A plugin's tools are
  `mcp__plugin_<plugin>_<server>__…`, so the `reflex-mcp` plugin sets it.
- **Path arguments on `rfx query`, `rfx refs` and `rfx locations`**, as in grep:
  `rfx locations X src/ lib/a.rs`. A directory covers everything under it, a file only
  itself, `.` the whole index; from a subdirectory a path is relative to it. Agents
  passed one (`rfx locations spawn_named tokio/src/`), got "unexpected argument", and
  went back to Grep for the rest of the session.
- **Linux musl binaries** (`x86_64-unknown-linux-musl`, `aarch64-unknown-linux-musl`,
  static). `npm install -g reflex-search` and the shell installer now work on Alpine;
  they failed with "Platform ... is not supported". A glibc older than the build's
  also gets the static musl binary.

### Changed

- **`rfx` in a subdirectory uses the project's index.** A search command (`query`,
  `refs`, `locations`, `stats`, `list-files`, `analyze`, `deps`, `context`) run in a
  directory with no `.reflex/` answers from the nearest parent directory's index,
  without leaving the git repository, and says so on stderr. It used to build a
  second index in the subdirectory. Paths and globs stay relative to the index root;
  a relative `rfx deps` path is rebased.
- **`rfx query --count --json` and `rfx analyze --json` carry `status` and
  `can_trust_results`**, like every other JSON answer.
- **`rfx deps --reverse --depth N` is an error.** `--reverse` lists direct importers
  only; the depth was ignored without a word.

### Fixed

- **A whole-identifier search for a name ending in `?` or `!` finds it.** `rfx
  locations 'blank?'` found 0 of 32 lines: the pattern was wrapped in `\b…\b`, and no
  word boundary follows `?`. `\b` now goes only at an edge that is a word character
  (`::new` still matches `Foo::new`). Plain `rfx refs` on liquid (Ruby) matched the
  traced call sites at F1 0.570 → 0.663.
- **Ruby heredocs and `%` literals are strings** (`<<~SQL`, `<<-X`, `%q(…)`, `%w[…]`,
  `%r{…}`; `#{…}` inside stays code). A name inside one was counted as code, so `rfx
  refs` listed template text as a call.
- **Kotlin: a nested class whose primary constructor is on the next line**
  (`class Builder` + newline + `internal constructor(…)`) no longer turns the rest of
  the file into one parse error. Its symbols, `--ast` matches and callers were lost:
  kotlinpoet writes 5 of its 125 files so (`TypeSpec`, `FileSpec`, `PropertySpec`,
  `ParameterSpec`, `TypeAliasSpec`).
- **`rfx mcp` and `rfx serve` no longer answer `stale` forever after an upgrade.** A
  `.reflex/` written by an older release was never rebuilt by a server: every answer
  said `can_trust_results: false` until someone ran `rfx index` by hand, and the
  warning told the agent to "rebuild with force", which no listed tool can do. A server
  now rebuilds a cache an older release wrote, once, at its first update. It still
  leaves a newer release's cache alone (two servers of different versions would
  rebuild it in turns), and the warning names `rfx index`. The automatic update of a
  CLI command had the same gap when the cache format had not changed; it now rebuilds
  another version's cache as `rfx index` does.

## [2.3.1] - 2026-10-31

### Changed

- **MCP: the server instructions are 539 characters shorter** (2,377 → 1,838). The
  exact call shapes and the argument-name rules are gone: Claude Code loads a tool's
  schema before its first call, and the server already rewrites `query`, `symbol`,
  `text`, `max_results` and `path` to the real names, with a warning. Every API call
  carries the instructions, so the fixed text Reflex adds to each call falls from
  8,315 to 7,776 characters (−6.5 %, −208 tokens). In Sonnet 5.5 sessions agents
  still chose Reflex, passed no wrong argument names and answered exactly.

## [2.3.0] - 2026-10-31

Several answers that were wrong without a warning are fixed. The first CLI command after
upgrading rebuilds the index once (2.2.0 wrote it); until then `rfx mcp` and `rfx serve`
answer from it marked `stale`.

### ⚠️ Breaking (MCP)

- **`list_locations` groups its matches by file.** `locations` is now
  `{path: [line, ...]}` instead of `[{path, line}, ...]`; with `preview: true` each line
  is `[line, text]`. Each flat match repeated its path and two key names: replayed on
  the 2026-09-30 benchmark sessions, grouping removes 51–64 % of the weighted size of
  Reflex's replies. `total_locations`, `status` and `can_trust_results` are unchanged.
  `REFLEX_MCP_GROUPED=0` restores the flat array; the `rfx mcp` startup line on stderr
  reports `grouped=on|off`.
- **Four tools are no longer in `tools/list`: `search_ast`, `gather_context`,
  `index_project`, `check_index_status`.** Claude Code sends every listed schema on every
  API call. These four were 2,203 of its 10,286 characters, and agents made 14 calls to
  them in 508 benchmark sessions. The fixed text Reflex adds to each call falls from
  12,653 to 10,386 characters (−18 %). They still answer a client that calls them by
  name, but Claude Code can call only listed tools. To list them, add
  `[mcp] extra_tools = ["search_ast", "gather_context"]` (any of the four) to
  `~/.reflex/config.toml`. `rfx mcp --no-update` lists `index_project` and
  `check_index_status`: without the automatic update they are the only way to refresh
  the index. When `index_project` is not listed, `action_required` and error advice
  name `rfx index` instead, and the instructions no longer mention the index tools. The
  startup line reports `unlisted=…`.
- **Six search parameters are no longer in the listed schemas: `exclude`, `force`,
  `dependencies`, `preview_length`, `expand`, `exact`.** Agents passed none of them in
  5,914 Reflex calls over 520 benchmark sessions (`exact` twice). The six schemas fall
  from 8,054 to 6,847 characters, about 490 tokens less on every API call. The server
  still accepts them. A pattern too broad to run by default now says to pass
  `"force": true` over MCP (the message named only the CLI's `--force`).
- **`search_regex` is no longer in `tools/list`: `search_code` takes `regex: true`.**
  The regex tool repeated `search_code`'s filters and answer in a second schema.
  `tools/list` falls from 6,959 to 5,938 characters (five tools), and the fixed text
  Reflex adds to each call from 9,300 to 8,315 (−11 %). A call to `search_regex` by
  name still runs, as `search_code` with `regex: true`, and answers with a deprecation
  warning. `regex: true` also works with `symbols: true` (the definitions whose lines
  match) and `mode: "count"`; `contains` adds nothing to a regex and is ignored.
  A literal search whose pattern looks like a regex (`\w`, `\s`, `\d`, `\b`, an escaped
  `.` or `(`, `.*`, `.+`) now says so in `warnings` and names `search_code` with
  `regex: true` (`--regex` on the CLI), also on `list_locations` and `find_references`,
  which take no `regex` key. Without the flag, `impl\s+\w+\s+for` counted the 1 line
  holding that text, against 58 regex matches, and said nothing. In Sonnet 5.5
  sessions of 12 regex questions, Reflex cost 1.02× Grep's cost (1.06× with
  `search_regex` listed), with exact answers in both.

### Added

- **Swift imports.** `get_dependencies`, `rfx deps` and `analyze` returned nothing for a
  `.swift` file, the same answer as a file with no imports. Swift has no tree-sitter
  grammar here, so imports are read from the text after comments and strings are
  blanked: every attribute, access level and kind (`@testable import`,
  `internal import os`, `import struct Foundation.URL`). Apple SDK and toolchain modules
  are stdlib. A target of the workspace's `Package.swift` (now a resolver config) is
  internal and resolves to every file of the target's directory (its `path:`, else
  `Sources/<name>`, `Tests/<name>`, `Plugins/<name>`). The files of a target are one
  unit for unused files and islands, like a Go package; executable, test, plugin and
  macro targets are entry points. `Pods/` and `Carthage/` are vendored for Swift.
  Alamofire and swift-argument-parser resolve 45/45 and 161/161 internal imports;
  swift-argument-parser's unused files fall from 171 (every Swift file) to 3. Xcode
  projects without a `Package.swift` have no targets to resolve to.

### Changed

- **The `list_locations` description says "every matching line", not "every match".**
  A line with two matches was always listed once, like `grep -n`. Agents that read
  "every match" counted occurrences on doubled lines and read files to check.
- **The instructions send "used in code, not in comments or strings" questions to
  `find_references`, and say its answer needs no re-check.** Its description now says
  it takes any identifier, not only a symbol. Before, agents answered such questions
  with `list_locations preview:true` and read every line, comments included. On 36
  such questions (names with 100–400 grep lines, Sonnet 5.5): Reflex 0.72–0.77× Grep's
  weighted tokens and 0.64–0.69× its cost (was 1.05–1.26× weighted), accuracy 1.000
  (Grep 0.972). Plain "every occurrence" questions did not move to `find_references`.

### Fixed

- **`find_references` kept matches inside multi-line comments and strings.** It read
  each matching line alone, so a line inside a `/* … */` or `/*! … */` block, or a line
  of a string that spans lines, counted as a usage. It now reads the whole file with the
  same comment and string rules, and falls back to the line when the file does not scan
  cleanly. A comment-only line whose code match is a longer identifier (`async_op_span`
  for `async_op`) is no longer kept either. On 137 names in the benchmark corpora,
  against a Rust lexer written apart from Reflex: exact on 109 → 137 names, 59 kept
  comment/string lines → 0, no code line lost. Grep returns 2,261 lines for those
  names; 1,113 of them are code.

- **`swift` is a language name.** Swift files are indexed as text with
  `language: "swift"`, but `--lang swift` (`rfx query`, `rfx list-files`, `rfx index
  --languages`), `rfx serve` and MCP `lang` rejected the name as unknown, so no search
  could select them. Now `swift` selects them. Swift has no symbol parser, so a symbol
  search on Swift (`--symbols`, `--kind`, `symbols: true`, the `find_references`
  definition) finds nothing; it now says why in `warnings` (on stderr in the CLI), not
  with a silent zero. A full-text search carries no warning.
- **An unknown `lang` is an MCP error, not a search of every language.** Each tool
  turned a name it did not know into no filter: `search_code` with `lang: "pyhton"`
  returned matches in every language, with no warning. Now it is JSON-RPC `-32602`,
  `Unknown language "pyhton" for search_code. Supported: …`, like `rfx query --lang` and
  `rfx serve`. The same holds for each name in `index_project`'s `languages`, which were
  dropped. Names still match without case, and an empty `lang` still means no filter.
- **`list_locations` with `dependencies: true` returns the imports.** The flag was
  accepted and the imports were loaded, but the reply never carried them. The reply now
  has `dependencies: {path: [import, ...]}` beside `locations`, in the grouped and the
  flat shape. Each list is the `get_dependencies` answer for that file. A matching file
  with no imports is left out.
- **No false "only supported for Rust files" warning with `dependencies`.** `search_code`
  (in `ai_instruction`) and `rfx query --dependencies --lang <not rust>` (on stderr) said
  no dependency data would be included, while the same reply carried it. Every language
  `lang` accepts, except Swift, has an import extractor, or (the text tiers) no imports
  at all.
- **`find_references` no longer drops call sites after a comment marker inside a
  string.** Each language filter took the first `//`, `#` or `/*` on a line as the start
  of a comment, wherever it was. So every match after `"https://…"`, `"#fff"` or
  `"src/*"` was dropped from MCP `find_references` and from the `--symbols` candidates.
  On a minified JS line, one early URL hid every later match. The filter now reads each
  line left to right and knows each language's strings, raw strings, char literals,
  comments, JS regex literals and PHP 8 `#[Attribute]`s. Code inside string
  interpolation is code: `${…}`, `#{…}`, `f"{…}"`, `$"{…}"`, Kotlin `$name`, PHP `{$…}`
  and `$name`. A string that does not close on its line now counts as code (the match is
  kept), because one line cannot tell the start of a string from its end. So
  `find_references` can return more references than 2.2.0 did.
- **`rfx snapshot diff` reports hotspots, cycles and islands.** The snapshot database
  had none of the columns the graph queries read, and each failed query read as an
  empty list: no hotspot changes, no new cycles, 0 islands. Snapshots now record them
  (snapshot `schema_version` 2). The first diff that reads a snapshot from 2.2.0 or
  older upgrades it in place. That snapshot has no walk order (id order is used), no
  vendored flags and no Go package groups, so its island count can include vendored
  files. A graph query that fails now fails the diff.
- **The same index prints the same output.** These lists came out in a random order:
  - `files_by_language` / `lines_by_language` in `rfx stats --json` and every
    `IndexStats` JSON: now by language name.
  - `rfx deps <file> --reverse` (tree format): now walk order, like `--format table`.
  - `rfx deps <file> --depth N` (every format) and MCP `get_dependencies` with `depth`:
    now by depth, then walk order.
  - `rfx pulse map` edges of equal weight: now by module name.
  - `rfx snapshot diff` hotspot changes of equal size, new cycles and resolved cycles:
    now by path.
- **Qt Linguist translation files are no longer parsed as TypeScript** (issue #39). They
  use the `.ts` extension too; on O3DE one 5.8 MB file took 19 s of a 21 s symbol pass.
  A `.ts` file that starts with `<?xml` or `<!DOCTYPE` is not parsed for symbols or
  imports. It stays searchable, and still reports `language: typescript`.

### Security

- **`zstd` 0.13 → 0.14.3** (`zstd-safe` 7 → 8.2.0) for RUSTSEC-2026-0391 (data from an
  abandoned stream leaks into the next stream on a reused context), RUSTSEC-2026-0398
  and RUSTSEC-2026-0403 (`zstd-safe` memory errors). The bundled zstd library stays
  1.5.7, so symbol cache blobs are unchanged and no index is rebuilt.

### Library

- `LineFilter::is_in_comment_or_string`: both questions with one scan of the line.
- `DependencyIndex::get_transitive_deps_ordered`: transitive dependencies by depth, then
  walk order.
- `pulse::snapshot::upgrade_graph_schema`: brings a version 1 snapshot up to version 2.
- `parsers::is_qt_linguist_ts`.

## [2.2.0] - 2026-10-01

The import graph (`rfx deps`, `rfx analyze`, MCP `get_dependencies` / `analyze`) is now
accurate across languages, and vendored code leaves it. Search results are unchanged.
The first CLI command after upgrading rebuilds the index once (2.1.0 wrote it); until
then `rfx mcp` and `rfx serve` answer from it marked `stale`.

### Fixed

- **`analyze` and `get_dependencies` say when the import graph is incomplete.** When a
  language has 100+ internal imports and under half of them resolve to an indexed file,
  the answer carries a warning such as `Go: 135 of 52472 internal imports (0.3%) resolve
  to indexed files; …` (MCP `analyze`: `warnings[]`; MCP `get_dependencies`: a second
  `content` text item, the array is unchanged; CLI: `Warning:` on stderr, and
  `warnings` in `rfx analyze --json`). On 2.1.0 Go, Java, C# and Kotlin resolved 0.3–7 %
  of internal imports, so islands, unused files and hotspots for them were mostly noise.
- **Go imports resolve to their package.** A Go import names a directory, so it now
  reaches every non-`_test.go` file of that directory (`get_dependencies` lists them as
  `resolved_paths`). Modules match on a path boundary, longest first (`k8s.io/apiserver`
  is no longer read as `k8s.io/api` + `server`), and an import in no module of the
  workspace is External (`k8s.io/klog` beside `k8s.io/kubernetes` was Internal and
  unresolved). Files of one package count as one unit for islands and unused files.
  Kubernetes: 84 of 52,472 internal imports resolved (0.2 %) → 48,997 of 48,997;
  islands 27,303 → 1,368; unused files 27,371 → 4,802; `rfx analyze` 0.0 → 2.2 s.
- **Java and Kotlin imports resolve by the package a file declares.** `import a.b.C`
  reaches the file whose `package a.b` line declares `C` (as a file name or a top-level
  type, function, property, object or type alias), in whichever Maven/Gradle module it
  lives; `a.b.*` reaches the whole package. Kotlin can import Java and the reverse. The
  old resolver bound every import to the first module whose groupId matched and guessed
  one `src/main/java` path. Wildcard imports now keep their `.*` in `imported_path`
  (Kotlin dropped it, Java too). neo4j: 356 of 59,658 internal imports resolved (0.6 %)
  → 58,926 (98.8 %); islands 11,423 → 655; unused files 11,753 → 1,682.
- **C# `using` directives resolve to every file that declares the namespace** (block,
  nested and file-scoped declarations). A using whose root namespace no file declares
  (a NuGet package) is left out of the resolution rate. Whole-namespace edges are not
  used for cycles: a `using` is no evidence that one file uses another, and as file
  edges they made 11,130 cycles of dotnet/runtime. dotnet/runtime: 281 of 23,051
  internal usings resolved (1.2 %) → 18,911 (82.0 %); islands 55,938 → 16,346; unused
  files 57,759 → 14,989; cycles 89 → 82.
- **Python imports resolve to packages and from the repo root.** An import tries
  `a/b.py`, then `a/b/__init__.py` (only the first was ever tried), with no leading `/`
  when the package is at the index root (that path fell to a fuzzy filename match,
  usually ambiguous). Relative imports resolve without a `pyproject.toml` / `setup.py`.
  `from x.y import a, b` no longer lists `x` among the imported symbols. Django: 1,662
  of 8,673 internal imports resolved (19.2 %) → 8,672 (100 %); islands 4,327 → 789;
  unused files 2,919 → 416.
- **Vendored code stays searchable but leaves the import graph.** A repository that
  commits its dependencies now gets the graph a repository that gitignores them gets:
  vendored files are not islands, unused files, hotspots, cycle members or `deps`
  targets, and imports of them stay External. Reflex recognises Go `vendor/` (with
  `vendor/modules.txt`), Composer `vendor/` (`vendor/composer/installed.json`),
  `cargo vendor` crates (`.cargo-checksum.json`), virtualenvs (`pyvenv.cfg`),
  `node_modules`, `bower_components`, `site-packages`, installed gems
  (`ruby/<version>/gems`), `build.zig.zon` path dependencies, and per-language
  directory names (`third_party/` everywhere but Go, PHP, Rust and Ruby; also
  `vendor/`, `external/`, `extern/`, `deps/` for C/C++, `vendor/` for JS/TS, `_vendor/`
  for Python). `[index.vendored] patterns` (gitignore rules) adds a directory, and
  `!dir/` marks one as project code. `analyze` reports `vendored_files`, and `deps` on
  a vendored file says it is not in the graph. A vendored `Cargo.toml` or gemspec no
  longer makes its crate or gem Internal. Kubernetes (4,241 vendored files): islands
  1,368 → 530, unused files 4,802 → 579. tokio after `cargo vendor` (7,982 vendored
  files) answers exactly as tokio without it. A Composer project with `vendor/`
  committed: islands 7,907 → 47, unused files 7,860 → 1.
- **Paths resolve the same from any working directory.** The C, C++, Zig and Ruby
  resolvers called `canonicalize()`, which reads the disk relative to the process's
  working directory: in-process indexing lost every relative include, and under
  `rfx index` the absolute result was cut at the first `src`/`app`/`lib` or reduced
  to its file name. Paths are now folded lexically and looked up relative to the
  root. Candidates are exact paths; only C/C++ fall back to a suffix match, which now
  matches whole path segments (`a.h` is no longer `lib/xa.h`).
- **Rust workspace crates.** A cross-crate `use b::thing` falls back to shorter
  module paths and the crate root (`thing` in `b/src/lib.rs`), and a crate `b-core`
  is imported as `b_core`. tokio: 86.5 % → 90.4 % of 1,593 internal imports,
  islands 110 → 68.
- **Zig sibling imports and build modules.** `@import("tree.zig")` (no `./`) is a
  file import, and a module a `build.zig` defines (`b.addModule("stdx", …)`, or
  `b.createModule` named by `.addImport("vsr", …)`) resolves to its root file.
  tigerbeetle: Zig internal imports 489 → 1,118 (all resolved), islands 107 → 48.
- **Python `from pkg import submodule`** reaches `pkg/submodule.py` as well as
  `pkg/__init__.py` (`from django.db import models`). django: edges 8,684 → 10,145,
  unused files 355 → 330.
- **Ruby requires search every workspace gem's `lib/`** (`require "rails/command"` is
  in railties), a require whose first segment a gem's `lib/` provides is Internal
  (`active_support` is in the gem `activesupport`), and `require_relative "x"` is no
  longer External. rails: internal requires 555 → 2,883 (97.1 % resolved), islands
  3,115 → 1,689, unused files 1,435 → 712.
- **PHP uses follow `composer.json`.** `autoload-dev` and PSR-0 are read, every
  directory of a prefix is tried, and with `composer.json` a `use` is Internal
  exactly when a project autoload prefix holds it (`Illuminate\…` is External).
  `use A\B as C` no longer stores `C`; `use A\{B, C}` stores `A\B` and `A\C`.
  laravel: 57.8 % → 98.9 % resolved, islands 630 → 427.
- **C# `using static A.B.C` and `using X = A.B.C`** reach the files declaring `C` in
  `A.B` (a type or a namespace); the alias `X` is no longer stored as a using, and
  usings and namespaces inside `#if` blocks count. dotnet/runtime: C# 82.0 % →
  88.6 % resolved.
- Hotspots count distinct importers (a file with two imports of one target counted
  twice), and one cycle is no longer reported twice when a file imports a target twice.
- Text, lock and generated files are no longer islands or unused files (every README
  and lock file was both). Entry points now cover `main.go`, `*_test.go`, `testdata/`,
  `Program.cs`, `*Test(s)`/`*IT` Java, Kotlin and C# files, `__main__.py`, `manage.py`,
  `conftest.py`, `setup.py`, `*_test.py`, and test directories at any depth.

## [2.1.0] - 2026-09-30

### Added

- **Every command answers from an up-to-date index; `rfx index` is no longer needed
  after an edit.** `rfx query`, `rfx deps`, `rfx analyze`, `rfx stats`, `rfx context`,
  `rfx list-files`, `rfx ask`, `rfx snapshot`, `rfx pulse`, interactive mode, `rfx mcp`
  tools and `rfx serve` compare the tree with the index (the same check behind
  `status` / `can_trust_results`) and, when it is stale, update it before they answer:
  only the changed files for an edit, a full incremental run for many changes or an
  ignore-file / `.reflex/config.toml` edit. A search runs alongside the check, so a fresh
  index costs nothing extra; a stale one is updated and searched again, and the answer
  reports `status: fresh`. A missing index is built. A command waits for another index
  run rather than answer from a stale index.
- **`--no-update`** (every command, before or after the subcommand; also
  `rfx mcp --no-update`, `rfx serve --no-update`) answers from the index as it is, as
  before, including the "Index not found" error.
- If an update cannot run (a read-only `.reflex/`, a cache another rfx version wrote in
  `rfx mcp` / `rfx serve`), the command still answers, from the index it has, marked
  `stale`, with the reason in `warnings`. The CLI rebuilds another version's cache, as
  `rfx index` does; the servers do not (two servers of different versions would rebuild
  it in turns).
- `--timing` / `REFLEX_MCP_TIMING=1`: `timings.update_us` when an update ran.
- **MCP: agents are no longer told to call `check_index_status` or `index_project`.** The
  server instructions and every tool description now say the index is updated before
  each call; `index_project` is for a forced rebuild. Every JSON-object answer carries
  `status` and `can_trust_results`: `list_locations`, `count_occurrences`,
  `find_references`, `mode: "count"` and the structural tools lacked
  `can_trust_results` (array answers and `get_transitive_deps` still have none).
- `rfx index` remembers `--languages`; later automatic updates index the same languages.
  A plain `rfx index` clears it.

### ⚠️ Breaking (MCP)

- **`rfx mcp` lists 10 tools instead of 17, and their schemas are a quarter of the
  size** (`tools/list` 44 KB → 10.6 KB). Claude Code carries every listed schema on every
  turn; in long sessions that prefix was the whole token gap between Reflex and Grep.
  - `count_occurrences` → `search_code` with `mode: "count"` (now also returns `files`).
  - `get_dependents` → `get_dependencies` with `reverse: true`; `get_transitive_deps` →
    `get_dependencies` with `depth: N`.
  - `find_hotspots`, `find_circular`, `find_unused`, `find_islands`, `analyze_summary` →
    one `analyze` tool with `kind: "hotspots" | "circular" | "unused" | "islands" |
    "summary"`. `[mcp] enable_structural_tools = false` now hides only `analyze`.
  - The eight old names still work but are no longer listed; their answers carry a
    `warnings` entry naming the replacement (except the two that answer bare arrays,
    `get_dependents` and `get_transitive_deps`). Clients that allow-list tools by name
    must add `mcp__reflex__analyze`.
  - The matching, coverage and freshness rules moved from every tool description into
    the server instructions (said once per session).
- **`list_locations` takes `preview: true`**: each location also carries its matching line,
  trimmed and cut to 120 characters. Agents that needed to see the lines used to run the
  search again with grep.

### Fixed

- An edit to `.gitignore` (any directory), `.ignore`, `.rgignore` or
  `.reflex/config.toml` now makes the index stale (listed under `files_modified`): it
  changes which files are indexed, and was never reported.
- A tracked file that `.gitignore` ignores is no longer reported as `added` by every
  check (a fresh build was stale forever).
- After switching back to a branch indexed earlier, the check reported `fresh` while the
  index held the other branch's files. It now compares with the commit of the last
  index run.
- Background compaction no longer deletes the rows of missing files: the stores still
  returned them while the check could no longer see the deletion. `rfx index compact`
  reports `files_removed: 0`; index runs remove deleted files.
- `index_project`, `POST /index`, `rfx watch`, interactive mode and `rfx ask` indexed
  with default settings and ignored `.reflex/config.toml`. `index_project` and
  `POST /index` now wait for a concurrent index run instead of failing with
  `IndexLocked`.
- The version-mismatch rebuild in `rfx index` kept `--languages`.
- `rfx query --ast --json` reported `status: fresh` whatever the index state.
- `rfx watch` updates only the files it saw change (`Indexer::update_paths`) and reacts
  to ignore-file and config edits.

### Performance

- **`rfx index` updates the index instead of rebuilding it.** Files whose size and mtime
  match the index are no longer read; a change is published as a small delta over the
  existing stores (`.reflex/manifest.json` names them), and only the changed files' rows,
  dependencies and symbols are rewritten. Past 2000 changed files or 5 % of the indexed
  text the delta is merged into a new base, reusing the stored text of unchanged files.
  Kubernetes (27k files): a 1-file edit re-indexes in 0.3 s (was 8.5 s, ~1 GB), a run
  with nothing changed takes 0.19 s (was 0.9 s), a cold build 7.5 s (was 8.5 s).
  Search results, `rfx deps` / `rfx analyze` output, freshness fields and `rfx index
  --force` are unchanged: an updated index answers exactly as a fresh build of the same
  tree. The background symbol pass now parses only files whose content changed.
- The first `rfx index` after upgrading rebuilds the index once (the cache format
  changed). While a delta holds changes, `content.bin` / `trigrams.bin` are absent, so an
  older rfx stops with "Cache appears to be corrupted" instead of answering from stale
  stores; its `rfx index` rebuilds as usual.
- `.reflex/` holds new files: `manifest.json`, generation-numbered stores
  (`content.<g>.bin`, `trigrams.<g>.bin`, `trigrams.<g>.plan`, `delta.<g>.*`,
  `recent.<g>.*`), `resolver-configs.json` and `.index-run`. `content.bin` /
  `trigrams.bin` are hard links to the base while there is no delta.

### Library

- **`Indexer::update_paths(root, paths)`** brings the index up to date for a known set of
  changed files or directories without walking the tree (a 1-file edit on Kubernetes in
  about 50 ms). It falls back to `Indexer::index` when an ignore file,
  `.reflex/config.toml`, a resolver config (`go.mod`, `tsconfig.json`, …) or the branch
  changed. `rfx watch` and automatic updates use it.
- **`reflex::auto_update::update_if_stale(cache, opts)`** brings a stale index up to date
  (or builds a missing one) and says what it did; `QueryEngine::with_update(opts)` makes
  an engine do it before it answers. `QueryEngine::new` still answers from the index as
  it is. `query::update_plan` exposes the check's plan.

## [2.0.3] - 2026-09-28

### ⚠️ Breaking (Pulse)

- **`rfx pulse generate` builds the site with Astro Starlight instead of Zola, and `-o` now holds the finished static HTML** (was a Zola project with HTML in `-o/public/`). Upload `pulse-site/` as is; for GitHub Pages change `path: pulse-site/public` to `path: pulse-site`. An existing Zola output directory is refused until you pass `--clean`. Building needs **Node 22.12+** on `PATH` (or `REFLEX_PULSE_NODE`); the template's pinned packages (the site runtime) install once per template version into `~/.reflex/pulse/runtime/<id>/`, from a prebuilt checksummed tarball when one is published for the platform, else with `npm ci --ignore-scripts` (override the root with `REFLEX_PULSE_HOME`, or point `REFLEX_PULSE_RUNTIME` at a prepared directory). Node and `node_modules` never ship inside the rfx binary. Zola and Pagefind are no longer downloaded to `~/.reflex/bin`.
- **`rfx pulse wiki`, `rfx pulse onboard` and `rfx pulse timeline` are removed.** The site's module pages (Internals), overview (Docs) and per-release changelog replace them. `rfx pulse map` now draws the site's source modules (tests and fixtures are no longer nodes) and no longer emits `click` links to `/wiki/` pages.
- `--include` is ignored (the site always has its Docs and Internals tabs). `rfx pulse serve` serves the built HTML with a built-in server under the site's base path (no Node, no Zola); `--open` is replaced by `--no-open`, and `--host` is new.

### Pulse

- **The LLM cache now survives re-indexing.** The key was `blake3(snapshot_id + suffix + context)`, and the snapshot id is a timestamp, so every index change re-narrated every section and the CI cache in `pulse.yml` never produced a hit. The new write cache (`.reflex/pulse/write-cache/`) keys each answer by exactly what would be sent (task kind, prompt version, provider, model, output contract, system and user text). Measured on this repo: change one file, re-index (new snapshot), regenerate → 3 of 3 sections cached, 0 calls. Entries hold no timestamps, so the directory is safe to commit or keep in CI; unused entries are pruned after a successful run (the last 3 runs are kept). The old `.reflex/pulse/llm-cache/` is no longer read.
- **`rfx pulse generate` gains run control:** `--llm on|off|cache-only` (`--no-llm` still works; `cache-only` never calls, for CI jobs without secrets), `--dry-run` (per-kind table of tasks, cache hits and estimated tokens, then exit), `--max-llm-tokens` (defers the lowest-priority calls past the cap), `--force-renarrate[=SCOPES]` (e.g. `=overview,modules` or `=module:src/pulse*`; bare = all; the cache is never wiped), `--llm-model`, `--llm-cache-dir`, `--no-prune`. `--concurrency` defaults to 4 (was unlimited). A `[pulse.write]` section in `.reflex/config.toml` sets `provider`, `model`, `cache_dir`, `keep_runs`, `cache_model_agnostic`, `concurrency` and `max_llm_tokens`.
- **Failure handling:** a probe call runs first; an auth, unknown-model or bad-request error makes the whole run structural instead of producing a half-narrated site. Transient errors retry with backoff (honouring `Retry-After`), a 429 halves concurrency, and five consecutive failures stop the run. `rfx pulse glossary` gains `--no-llm`.
- **JSON sections use the provider's structured output.** The changelog and glossary tasks send a strict JSON schema (OpenAI/OpenRouter `json_schema`, Anthropic `output_config.format`, downgrading to `json_object` or prompt-only when an endpoint rejects it). The system prompt goes in the system role (cached by Anthropic). Anthropic requests no longer send `temperature`, which current Claude models reject. The post-processing pass that split camelCase words is gone: it also rewrote identifiers inside JSON answers.
- A changelog whose LLM answer fails to parse no longer reports `narrated: true`.
- **The changelog is one page per release.** Releases come from semver git tags (newest 12) plus Unreleased. Each release page shows its `CHANGELOG.md` section verbatim (the heading must name the version), then **API changes**: public items added, removed or with a changed declaration, found by extracting both versions of every changed source file from git (one `git cat-file --batch` process; each list capped at 100 with true totals), then the commits grouped by conventional type. The index lists every release with its date, commit count and `+added −removed ~changed`. On this repository v2.0.0 reports exactly the breaking changes its notes describe (`FileLocation::byte_offset` removed, `FileLocation::new` and `PaginationInfo::total` changed).
- **LLM prose is grounded and verified.** Each narrative section (home overview, architecture, module summaries) is written only from a numbered evidence pack built from the index: module and file doc comments, documented items, dependency edges, README sections, CLI commands, and **capabilities proved by imports** (`axum` → HTTP server, `ratatui` → terminal UI, `rusqlite` → database; each with its import line, also listed on the module's Internals page). The model returns sentences with citations; a deterministic gate drops any sentence that cites nothing, names code the index does not know or no cited fact names, states a number no cited fact has, or claims a capability no cited fact proves. A section that loses too much falls back to its structural text. Kept prose shows its sources and is labelled as LLM-written; `--explain` prints every dropped sentence and why, and `.reflex/pulse/reports/write-report.json` records them. On this repository: 10 sections, 43 sentences kept, 0 dropped, 13.1k input tokens (the previous module prompts alone were ~330k). This removes the old onboarding's "`src/interactive` provides an HTTP server" class of error: filename guessing is gone.
- **The generated site is a two-tab docs site.** Docs: home (README tagline and introduction, key numbers), CLI and API reference, changelog. Internals: architecture (module graph), dependency map, one page per module. Rust renders every page to sanitised HTML (raw HTML in doc comments shows as text, links keep only safe schemes, code is highlighted for light and dark themes, long `fn` signatures wrap like rustfmt) and Starlight provides the layout, sidebar per tab, table of contents, search (Pagefind) and theme switch. Mermaid diagrams are bundled and load only on pages that have one, with clickable modules; the site makes no requests to other origins. This repository: 438 pages in 5.5 s end to end (Astro 4.6 s). New flags: `--no-build` (write the site project and stop), `--offline`, `--verbose-build`. LLM prose is labelled on the page. See `.context/PULSE_RENDERER_SPIKE.md` for the renderer measurements.
- openai-compatible endpoints join the provider auto-detection fallback when `openai_compatible_base_url` is set.
- **New `rfx pulse model [--json]`**: builds the renderer-independent Docs Model — two tabs (Docs, Internals), pages with stable routes, a fact store holding every number with its provenance, and narrative slots with structural fallbacks. Modules come from **source files only**: every indexed file gets a role (source, test, fixture, example, bench, generated, vendor, build, docs, config, lock), so `tests/corpus/*` and `build.rs` are no longer modules (on this repo: 101 fixture and 31 test files). Links are targets resolved by one linker (no hard-coded `/wiki/` paths), source links are permalinks to the indexed commit, and slugs persist in `.reflex/pulse/slugs.json`. The JSON is deterministic. The site is rendered from this model.
- **The Docs Model has an API and CLI reference.** A new extractor (`parsers::api`) reads each Rust source file's documented surface — signatures, doc comments (summary, `# Errors`/`# Panics`/`# Examples` sections, examples with rustdoc's hidden lines removed, intra-doc links), visibility, fields, variants, trait and `impl` members, deprecation — and caches it by content hash in `.reflex/pulse/api.db` (this repo: 125 files in 172 ms cold, then free). A surface resolver walks each crate from `Cargo.toml` through `mod` declarations, decides what a user can reach (`pub` all the way down, `#[doc(hidden)]` excluded, `pub use` re-exports inlined like rustdoc), and attaches `impl` members to their types. The Docs tab gets one page per public module and per public type, with anchored symbols and working intra-doc links, plus one page per command read from clap's derive attributes (usage, arguments, options with defaults, subcommands). `pulse.toml` at the repository root (committable) or `[pulse.docs]` sets `library = false` for CLI-first projects and `include = ["crate::module"]`. The extraction does not run during `rfx index`. **Python** (packages from `pyproject.toml`; `__all__` when it is a literal list, else the underscore rule; Google, NumPy and Sphinx docstrings to Markdown; `:class:`/`:func:` roles as links) and **Go** (packages of each `go.mod` module; exported names; `internal/` and `package main` excluded; `[Name]` doc links) get the same reference pages; their API changes also appear on release pages.
- **Prebuilt site runtime.** `rfx pulse generate` downloads a pruned `node_modules` tarball for the platform (about 33 MB, linux/darwin x64 and arm64, win32 x64) from the `pulse-runtime-<id>` GitHub prerelease instead of running `npm ci`. The SHA-256 comes from `pulse-template/runtime.lock.json`, compiled into the binary; a mismatch or any download error falls back to `npm ci`. `REFLEX_PULSE_MIRROR` replaces the download base. `<id>` hashes the template's `package.json` and `package-lock.json`, so rfx releases that share packages share one download. The `Pulse runtime` workflow builds, smoke-tests and publishes the tarballs and opens a PR that updates the lock.
- **`rfx pulse runtime key|status|install`**: print the runtime id (a CI cache key), show Node / runtime / prebuilt status, or install ahead of time.
- **GitHub Action** `reflex-search/reflex/.github/actions/pulse`: installs rfx (or uses the one on `PATH`), sets up Node, caches the site runtime and the LLM write cache, runs `rfx index` and `rfx pulse generate`. Reflex's own `pulse.yml` uses it.

Library: `LlmProvider` gains `complete_request(&CompletionRequest) -> CompletionResponse` (system prompt, `OutputMode`, `max_tokens`, usage, stop reason), `model()` and `caps()`; failures carry a classified `ProviderError` (`downcast_ref`). `complete()` and `rfx ask` are unchanged. `pulse::llm_cache` is removed; `pulse::write` replaces it.

## [2.0.0] - 2026-09-23

A major version: the on-disk index formats, the MCP pagination fields, glob anchoring, the freshness contract and the default coverage rule all change (below). Every existing `.reflex/` cache is rebuilt once by `rfx index`.

### ⚠️ Breaking

- `trigrams.bin` V4 and `content.bin` V2 — **re-index required**. A V3 index is served from an in-memory rebuild (slow) until `rfx index` runs; `rfx index` detects the schema change and rebuilds in full. Postings are now one per distinct trigram per line, grouped into per-file blocks, with no byte offsets: 3.9x → 0.9x of corpus size on the synthetic latency corpus (127 MB → 30 MB), 1.4x on the Reflex repo. `TrigramIndex::load` is O(files) — the directory is binary-searched in the mmap instead of being decoded and re-sorted. `FileLocation` (library API) drops `byte_offset`; `FileLocation::new` takes `(file_id, line_no)`.

- A list-mode `search_code` / `search_regex` (and `rfx query` with a limit) stops verifying once the page is full. The page is unchanged, but **`pagination.total` / `total_count` is `null` whenever the new `total_is_exact` is `false`** (`PaginationInfo.total` is `Option<usize>` in the library API). It was briefly the number verified before the page filled, which the field test showed is not a total (`851` for a term with 18,752 matches) and which every existing reader took as one. `approx_total` is a **sampled estimate**: after the page fills, 32 files spread over the remaining candidates (at most 16 candidate lines each) are verified and the hit rate scaled over the rest; when 32 files or 128 lines or fewer remain, the search simply finishes and the total is exact. Synthetic corpus: `config` estimated 52010 (exact 52010), `ident_7` 26580 (exact 26969); expect roughly ±30% when hits cluster in a few files. The field is omitted for a regex with no literal (every line a candidate). `has_more` is `true` whenever the total is not exact. `mode: "count"`, `count_occurrences`, `list_locations`, `find_references` (`total_references`), symbol/AST searches and no-limit searches keep exact totals. The CLI prints `Found 10 results (~1234 total, estimated)` and points at `--count`. `PaginationInfo::exact_total()` / `best_total()` are the two honest readers.

- Glob filters follow **gitignore / ripgrep rules**: `glob` and `exclude` on every MCP search tool, `rfx query --glob` / `--exclude`, `rfx list-files --glob`, and `[index] include.patterns` / `exclude.patterns`. A pattern containing `/` is anchored at the index root, so `src/**/*.rs` no longer matches `vendor/src/x.rs` (field test: 7131 hits against ripgrep's 6770); write `**/src/**/*.rs` for the old behaviour. A bare name (`*.rs`, `Makefile`) still matches at any depth, a trailing `/` names a directory anywhere (`target/`), a leading `./` is dropped, and `*` no longer crosses `/` (`src/*.rs` is "directly in `src/`", as the `--glob` help always claimed). `[index] include/exclude` patterns were parsed but never applied; they now drive the walker, the working-tree freshness check and the watcher, so an existing config that sets them will shrink the index on the next `rfx index`. `query::result::build_glob_set` (library API) is the one compiler.

- **Freshness is judged by file content, not by commit.** `meta.db` gains a per-file fingerprint (`files.size`, `mtime_ns`, `hash`, `dirty_at_index`; the schema hash forces the rebuild that the V4 format already requires). `check_index_status` and the `status` / `can_trust_results` on every response now compare the working tree to what the index holds: a path `git status` lists whose bytes the index already has is NOT stale, and a commit of already-indexed content, or a `git checkout -b` on the same tree, no longer reports stale (`details.indexed_commit` and `details.current_commit` may differ while status is `fresh`). Reverting a file after its edit was indexed IS stale, which `git status` alone could never say. **Outside a git repository the tree is now walked** (was: always `fresh`). The `reason` text changed from `Working tree has uncommitted changes since indexing (…)` to `Files changed since the index was built (…)`; `details` gains `indexed_at` and `checked_by` (`"git"` | `"walk"`) and is present on `check_index_status` even when fresh. `QueryTimings` gains `status_compute_us`; `rfx query --timing` prints `status wait … (compute …)`. Library: `CacheManager::batch_update_files_and_branch` takes `&[FileRow]`; `GitState` gains `dirty_paths`; `QueryEngine::fresh_index_report` / `index_report_for` return `IndexStatusReport`.

- **The text tier is tracked-files-based, not an extension allowlist.** `[index] mode = "tracked"` (the new default) indexes every file `.gitignore` / `.ignore` / `.rgignore` / `[index] exclude` do not exclude and that is not under a dot-directory, unless a NUL byte anywhere in it says it is binary — ripgrep's defaults (`[index] hidden = true` walks dot-directories). Every count gap against ripgrep in the field test was a file outside the old list (`composer.lock`, `OWNERS`, `SECURITY_CONTACTS`, `.po`, `.jsonl`, `.css`, `.githooks/*`, lock files); an allowlist can never be complete. `OWNERS`, `foo.po`, `a.css` and every other unlisted or extensionless name are now `language: "text"`; non-UTF-8 files are decoded lossily instead of dropped; code without a working grammar (Swift) is indexed as text. **The index grows on data-heavy trees**: prose costs ~2.5x its bytes in trigrams.bin against ~1.4x for code, because a posting is one per distinct trigram per line and a prose line is nearly all distinct trigrams — this is also why Kubernetes indexes at 2.1x and PHP-heavy Hearth at 1.3x. `[index] mode = "allowlist"` restores the 1.7.2 rule (code plus the fixed docs/config extension list, no lock files). `Language::from_path` never returns `Unknown` any more; `Language::is_indexable` is true for every tier and `PathPolicy::classify` decides what a given config indexes. Dot-directories stay skipped (`[index] hidden = true` walks them; `.git/` and `.reflex/` never).

### Performance

- **The background symbol pass is ~13x faster and its cache ~9x smaller.** Kubernetes (27,448 indexed files, 15,436 with a symbol parser, 16 cores): `rfx index-symbols-internal` 44.9 s → 3.4 s wall, 131 s → 25 s CPU, `symbols` table 256 MB → 29 MB; every file's symbols are identical before and after (per-file comparison of all 15,436 decoded blobs, plus `tests/symbol_equivalence.rs` snapshots generated on the old code). What changed:
  - **One tree-sitter query per language per file** (`parsers::LanguageQueries` / `MatchTable`): each module's 6–14 per-kind queries are compiled once per process into one combined query and run in a single walk of the tree, with matches bucketed per original query so the output order is unchanged. Before, every query was recompiled for every file and each ran its own full tree walk — 70% of extraction CPU on Go, more than parsing itself. The query path (`--symbols`, `find_references`) parses cache misses with the same code: latency harness `symbol_lookup` 7.1 → 2.9 ms, `find_references` 14.2 → 6.2 ms.
  - **Previews are found from the symbol's byte offset** (`preview::extract_preview_from_byte`, one `memrchr` for the line start) instead of `lines().skip(n)` from byte 0 per symbol, which made extraction quadratic in file size. Output is identical: tree-sitter rows and `str::lines` both count `\n` only.
  - **Streaming single-writer pipeline** (`background_indexer`): workers parse from `content.bin` and encode; one writer thread owns the connection and commits 1024-file batches (~27 commits instead of 215), retrying a failed batch once and counting it as `write_failed_files` — never as a parse failure. The per-file cache check (a new SQLite connection and two queries per file, on the main thread) is one `SELECT` of every cached `(file_id, hash)` up front; the writer needs no per-file id lookup. Cancellation (`rfx index` waiting for the database) is relayed to workers within 200 ms.
  - **Symbol blobs are zstd-compressed** (`symbol_cache::encode_symbols` / `decode_symbols`; raw JSON under 256 bytes; a 4-byte magic distinguishes the two). `SYMBOL_FORMAT_VERSION` 2 → 3, so an existing symbol cache is dropped and rebuilt once, by the pass that is now ~13x faster. Readers (`SymbolCache`, Pulse glossary/onboard) decode through one helper. `SymbolCache::stats().cache_size_bytes` is now the compressed size.
  - **Thread policy**: `[performance] symbol_threads` (`0` = 50% of cores, up to 32; `REFLEX_SYMBOL_THREADS` overrides), was a fixed 27.5%.
  - Files with no symbol parser (text tiers, Swift) are skipped rather than stored as empty rows: `processed_files` still counts them, `SymbolCache::stats().total_files` no longer does.

- **`rfx index` full rebuilds are ~70x faster on large trees, with lower peak memory and byte-identical output.** Kubernetes (27,448 files, 245 MB, 16 cores): 532 s → 7.7 s wall (`trigrams.bin` and `content.bin` byte-for-byte identical, peak RSS 1.37 GB → 1.05 GB). Where the time went, and what changed:
  - **Dependency recording was 95% of the run (504 s).** Every import lookup opened a new SQLite connection (with the WAL and foreign-key pragmas), and every miss ran `SELECT … WHERE path LIKE '%' || ?` — a full scan of the `files` table, ~9 ms each, ~53k times on Kubernetes. Each file also paid an autocommit `DELETE` and a transaction commit (two fsyncs), and every export row its own connection and commit. The indexer now builds one in-memory `PathResolver` from the `files` table (exact match, then a binary-searched unique-suffix match) and writes every dependency and export row through one `DependencyWriter` transaction with prepared statements: 504 s → 1.1 s for the same 97,151 rows. The suffix match is ASCII-case-insensitive like `LIKE`, but `_` and `%` are literal: `foo_bar.h` no longer also matches `fooXbar.h` (which reported a false ambiguity and left the import unresolved), so a few more imports may resolve on trees with such names. `DependencyIndex::get_file_id_by_path` (CLI/MCP readers) is unchanged.
  - **Trigram extraction ran on the main thread** (`HashMap` entry per posting, ~11 MB/s), partials stored 8 bytes per posting, and the merge re-encoded every list and then read the whole data section back into memory to insert the directory. Extraction now runs in the read pool (`trigram_build::extract_trigram_run`), each batch is built per top-byte shard in parallel with no sort and no dedup (`TrigramIndexBuilder`), partials are V4-encoded, and the merge copies bytes (rewriting one file-id delta per list) in a single pass because the trigram count is known up front: the batch loop 22 s → 4.2 s (3.4 s of it reading, hashing and tree-sitter import extraction), the final write 5 s → 0.2 s, and no copy of `trigrams.bin` in RAM. Batches are bounded by bytes as well as files (`REFLEX_INDEX_BATCH_FILES`, default 5000; `REFLEX_INDEX_BATCH_BYTES`, default 48 MiB), so a 9,000-file tree of large files no longer builds one giant in-memory index; a single-batch tree never creates `trigram_temp/`, and a stale `trigram_temp/` from a killed run is removed on the next start.
  - tree-sitter dependency queries are compiled once per process (`parsers::cached_query`) instead of once per file; TypeScript/JavaScript/Vue files are parsed once for imports and re-exports instead of twice; `tsconfig.json` files are parsed once per run instead of three times.
  - The indexing pool's auto thread cap is 32 (80% of cores), the query pool's rule; it was 8, chosen when the trigram build was serial. `[performance] parallel_threads` still overrides.
  - `RUST_LOG=info rfx index` logs per-phase timings (`phase read+extract`, `phase files+branch transaction`, `phase dependencies+exports`, `phase trigram write`).

- **Count mode no longer materialises results.** `--count`, `mode: "count"` and `count_occurrences` set `QueryFilter.count_only`: the verifier returns `(lines, files)` from one parallel pass with no `SearchResult`, no preview, no path clone and no grouping (`QueryResponse.file_count` carries the file count). Hearth `realm --count`: 18733 lines in 6 ms (was ~30 ms); Kubernetes `(?i)kubernetes --count`: 115539 lines, verify 35 ms, 55 ms engine time with a warm freshness memo (was 159 ms through MCP; ripgrep 80 ms). Without a page budget the doubling verify rounds (16, 32, …) are replaced by one round, so no pool drain waits on the slowest file at each boundary. The synthetic `common_word_count` shape over MCP: 22 ms → 7 ms.
- **CLI open is O(1).** `content.bin` V2 stores its file index as a fixed-width table (28 bytes per file: offset, length, path position, path length) followed by the path blob, read in place at `index_offset + file_id * 28`; `trigrams.bin`'s path section is validated but no longer decoded on load (`TrigramIndex::get_file` decodes it on first request); `OpenIndex` builds its `path → id` map only when a symbol or AST query asks, and the rayon pool on first parallel use. Kubernetes (24k files): open 12–13 ms → 0.4 ms; Hearth 0.7 → 0.24 ms. What is left of the CLI zero-hit floor is `git status` itself, which now runs on its own thread beside the search: Hearth 11–13 ms wall, Kubernetes 85 ms, of which 75 ms is `git status` itself — 60 ms of that its untracked-file scan, which `files_added` needs (the MCP server pays it once per `REFLEX_FRESHNESS_TTL_MS`). `--timing` reports `status wait` (what the query waited) and `compute` (what the check cost) separately.

Field test (29 MB / 1875 files / 16 cores, warm cache): ripgrep won 6–10x on plain queries and 45–56x on common words. On the synthetic 30 MB latency corpus, medians before → after: MCP zero-hit call 10.1 → 0.07 ms; common word first page 743 → 2.7 ms; common word count 797 → 25 ms; regex `fn (get|set)_\w+` 484 → 10 ms; common identifier first page 3690 → 2.5 ms. `trigrams.bin` 127 MB → 30 MB on that corpus.

- Posting-list intersection is a linear sorted merge with a streaming decoder (only the smallest list is materialised); it was quadratic (`HashSet` retain plus a linear `find` per candidate). The intersection also stops once the next list is far larger than the surviving candidate set, leaving the exact, parallel line verification to finish the job.
- `rfx mcp` and `rfx serve` keep the index open across calls (memory maps, path→id map, query thread pool) and reopen only when the files change on disk or after `index_project`. The per-query `PRAGMA quick_check`, `cache.stats()` (a SQLite open plus a `git` subprocess for the broad-query guard) and two further `git` spawns are gone from the query path; the freshness verdict is one memoised snapshot per workspace, invalidated by every index write (this also fixes `index_project` leaving a stale verdict in the memo for up to the TTL).
- The whole-identifier matcher is compiled once per query, not once per candidate line.
- Regex search verifies only the candidate lines its literals name, in parallel; it scanned every line of every candidate file on one thread. The literal extractor now drops the atom before `?`, `*` and `{0,n}` (`foobar?` → `fooba`), which also fixes a pre-existing file-level miss.
- The zero-result hint (`N substring matches — pass contains:true`) is counted during the search; the MCP layer no longer runs a second full search for it.
- Query-time verification runs on a pool sized by `[performance] parallel_threads` (previously ignored by the query path).
- `--symbols` / `symbols: true` / `find_references` — the one shape the field test found unchanged (40 ms engine against a 16–25 ms floor). The symbol path opened `meta.db` three to four times per query (each with the WAL and foreign-key pragmas) and re-ran the symbol-cache schema migration every time; it now uses one connection held on the shared index handle, opened on first use. It spawned `git rev-parse` per query; the branch is read from `.git/HEAD`. It loaded every file hash on the branch (a three-way join over the whole index) and then looked up every candidate's id in a second query; one query fetches ids and hashes for the candidate paths only. Its comment/string pre-filter scanned every line of every candidate file on one thread; it now checks only the candidate lines, in parallel. Cache misses were written one connection and one `INSERT` at a time from inside the parse pool; they are committed in one transaction afterwards. Synthetic corpus, `get_1234 --symbols`: 15–16 ms → 7–9 ms engine time, with the plain query on the same pattern at 6–9 ms — the symbol overhead fell from ~7 ms to ~2 ms. The latency harness gains `symbol_lookup` (in-process median 7.1 ms, MCP 6.2 ms; budget 25 ms) and `find_references` (14.2 / 13.0 ms; budget 30 ms).

### Added

- **Lock and generated tiers.** Lock files (`Cargo.lock`, `package-lock.json`, `*-lock.json`, `*.lock`, `yarn.lock`, `pnpm-lock.yaml`, `go.sum`, `flake.lock`, `uv.lock`, `bun.lock`, …) are indexed as `lang: "lock"` and generated files judged by name (`*.pb.go`, `*_generated.*`, `*.generated.*`, `*.min.js`, `*.min.css`, `*.map`) as `lang: "generated"`, and both are **left out of every search unless asked for**: `include_locks` / `include_generated` on `search_code`, `search_regex`, `count_occurrences`, `list_locations` (`--include-locks` / `--include-generated` on the CLI), or `lang: "lock"` / `lang: "generated"` to select them alone. A zero result whose candidates were only such files carries `excluded_by_default: N` and a `hint` naming the switches, so "which lockfile pins serde 1.0.190" is no longer a confident zero with no way in. `rfx index` prints `Text: N files, Lock: N, Generated: N` and the number of binary files it skipped (`IndexStats.skipped_binary`). The `@generated` content marker is not read (language is derived from the path at query time). `tests/tracked_mode.rs` holds the handoff fixture and a ripgrep parity gate (`count_occurrences(contains:true, include_locks:true, include_generated:true)` equals `rg -c -F | sum`; skipped when `rg` is absent).
- `[index] mode = "tracked" | "allowlist"` and `[index] hidden = true | false` in `.reflex/config.toml`.

- **`ignore_case`** — `rfx query -i` / `--ignore-case`, `ignore_case=true` on `rfx serve`, and `ignore_case: true` on `search_code`, `search_regex`, `count_occurrences`, `list_locations` and `find_references`: `rg -i`, and with `contains` `rg -i -F`. A whole-identifier search stays whole-identifier (`realmid` finds `RealmId`, `realmId`, `REALMID`, not `realm_id`). The engine runs it as a `(?i)` regex whose literals are looked up under every case variant, so it costs about what the case-sensitive query costs (`QueryFilter.ignore_case` in the library API; `prepare_literal_pattern` does the rewrite, which carries no warning). Results keep `kind: text_match`. The zero-result substring `hint` is not produced under `ignore_case`.
- `timings.index_path` (`"trigram"` or `"scan"`) in `rfx query --timing --json` and `REFLEX_MCP_TIMING=1` responses: whether the candidates came from the inverted index or every line was verified (`IndexPath` in the library API). `scan` now only means a pattern shorter than 3 chars, a regex with no 3-byte literal, a non-ASCII literal under `(?i)`, or a keyword symbol query.
- MCP `paths: true` on `search_code` / `search_regex` returns `{status, can_trust_results, paths, total_files}` (plus `has_more` when a `limit` cut the list, and `warnings` / `hint` when set) instead of full columnar rows: 53 files cost 7172 bytes in the field test, against 1750 for `rg -l`.
- The latency harness gains `ci_regex` (`(?i)RARE_MARKER_Q7`; budget 40 ms, twice the case-sensitive `rare_ident`).
- `rfx index` prints `Index/corpus ratio: 1.4x (trigrams.bin …, content.bin …)`; `IndexStats` gains `corpus_bytes` and `trigram_index_bytes` (omitted from JSON when zero).
- `rfx query --timing` prints per-phase timings (open, candidates, verify, status, group) to stderr and includes a `timings` object with `--json`; `REFLEX_MCP_TIMING=1` adds the same object to `search_code` / `search_regex` responses.
- `QueryResponse.substring_hint_count`, `PaginationInfo.total_is_exact` / `approx_total`, `QueryFilter.require_exact_total` / `collect_timings` (library API).
- `tests/latency_budget.rs`: a latency harness over a deterministic synthetic 30 MB corpus, measured in-process and through a real `rfx mcp` stdio round-trip; CI enforces budgets with `REFLEX_LATENCY_BUDGET=1`. The CI performance step's filter was also fixed (it ran zero tests).
- `rfx query --pattern <p>` for patterns that begin with `-` (`--pattern '-> Result<'`); `rfx query -- '-> Result<'` still works, and `--help` now says so. The two forms conflict rather than silently picking one.
- Plain-text tier: `.bru` (Bruno API collections), and the extensionless `Makefile`, `Dockerfile` (plus `Dockerfile.<variant>`) and `Justfile`. Every count gap in the field test traced to these. `.mjs` / `.cjs` were always parsed as JavaScript; now documented. `Language::from_path` (library API) is the one classifier the indexer, watcher and query engine share; `is_text_tier_file` admits the new names.
- `QueryResponse.warnings` and `QueryResponse.hint` (library API): what the engine did to the query (a bracket rewrite) and, for a whole-identifier zero with substring matches, a ready-to-show sentence. `query::prepare_literal_pattern` / `substring_hint_text` are public.

### Fixed

- **Zero-result hints named lock/generated files for any exclusion; the coverage text claimed every tracked file.** The lock/generated candidate count was taken repo-wide, ignoring `file` / `glob`, so `count_occurrences {pattern:"runs-on", file:".github/"}` answered 0 with "6 candidate file(s) were lock or generated files" when the cause was a hidden path, and a file deleted and re-indexed got the same wrong hint. A zero result now carries **`excluded_reason`** — `hidden` (the filter names a dot-directory or dotfile: "use grep --hidden, or set `[index] hidden = true`"), `not_indexed` (the `file` filter names a path the index does not hold, with the reason read from disk: deleted / binary / larger than `max_file_size` / ignored by `.gitignore` / added since the last index), `lock_or_generated` (only when candidates UNDER the filter were lock/generated; `excluded_by_default` is now that scoped count), or `whole_identifier` (the substring hint) — chosen in that order, one hint, or none when no rule applies. The MCP `instructions` and every COVERAGE clause now say what is true: ripgrep's defaults, not gitignored, not binary, not under a dot-directory; `rfx index` prints the same and README gains a Coverage section. `index_project` / `rfx index` report **`deleted_files`** (the deletion was already handled; the report omitted it). `QueryResponse.excluded_reason` (library) is `Option<ExcludedReason>`.
- **A dirty working tree could never become `fresh`.** The freshness baseline was the indexed COMMIT, so after `index_project` had indexed exactly the dirty content, `check_index_status` still listed the same paths and every search answered `can_trust_results: false` until a `git commit`. An agent's session is dirty from its first edit to its last, so the flag read `false` for the entire session and protected nothing. Now (see Breaking): edit → `stale` naming the file; `index_project` → `fresh`, no commit needed. The candidate paths come from `git status`, from the paths that were dirty when the index was written, and from `git diff --name-only indexed..HEAD` when HEAD moved; each is confirmed by `(size, mtime_ns)` and, on a mismatch, by blake3, so a `touch` costs one hash and nothing else. Status on Hearth (1875 files, 3 dirty) stays under the 10 ms budget; the freshness check now runs on its own thread alongside the search, so on the CLI it no longer adds its git spawns to the zero-hit floor. `tests/mcp_freshness.rs` covers edit / add / delete / revert / commit / touch / new-branch, and `tests/freshness_no_git.rs` the same without git.
- **`(?i)` regexes scanned every file.** The literal extractor discarded every literal the moment it saw an `i` flag, so `(?i)kubernetes` — a pattern with a 10-character literal — verified all 6.6M lines of the Kubernetes checkout (387 ms against ripgrep's 166 ms) and printed `has no literals (≥3 chars), falling back to full content scan`. It was the one query shape whose time grew with corpus size. A literal under `(?i)`, `(?i:…)` or `(?im)` is now looked up under every ASCII case variant of each of its trigrams (`TrigramIndex::search_candidates_fold`), intersected cheapest-first with the same early stop as a plain query, then verified by the regex as before. Because the regex crate's Unicode simple case folding also lets `k` match U+212A KELVIN SIGN and `s` match U+017F LONG S, a literal containing `k` or `s` also unions the lines carrying those two characters (`exotic_fold_lines`; a few hundred directory probes that miss on any code corpus), so counts stay equal to ripgrep `-i`. A non-ASCII literal under `(?i)` still scans, with a warning that says why. Hearth (29 MB): `rfx query '(?i)realmid' --regex --count` finds 3720 lines (ripgrep `-i`: 3720) with 3762 candidate lines from the index, verify 4 ms against 4 ms for the case-sensitive `RealmId` regex, 23 ms engine time end to end; `realmid -i` is 3620 (ripgrep `-iw`: 3620). Synthetic latency corpus: `ci_regex` median 0.27 ms in-process, 0.35 ms over MCP stdio. Kubernetes (6.6M lines): `(?i)kubernetes --count` finds 114244 lines, unchanged, with the candidate phase at 10 ms against 9 ms for the case-sensitive regex; the old scan verified for 210 ms, the index path verifies for 80 ms. The rest of that query's ~220 ms is materialising and grouping 114k results plus the git freshness check, which count mode does not need and which a later change should skip.
- Regex candidate union: the per-literal `BTreeMap` merge is replaced by one sort of the concatenated lists (skipped for a single literal), which was ~8 ms per 100k locations on every regex query. The "no literals" warning is now also carried in `warnings[]` (JSON, MCP), and is not printed for a two-character `ignore_case` literal, which scans silently like its case-sensitive twin.
- **Regex literal extraction had four false negatives**, each a line the regex matched that the trigram candidates never named: a scoped flag group `(?i:foo)bar` swallowed `foo`; an alternation with a branch shorter than 3 chars, `(abc|de)f`, emitted `abc` as if required, so `def` lines were never verified; an optional group `(abc)?x` emitted `abc`; and `\p{Lu}`, `\x41`, `\u{..}`, `\A`, `\z` pushed their escape letter into the literal (`abc\p{Lu}` searched for `abcp`). A character class body was also a literal (`[abc]def` searched for `abc`), a `?` after another quantifier (`abc+?`) popped a second character, and the `x` (verbose) flag was ignored. `tests/regex_candidate_lines.rs` now brute-forces all of these against the regex crate.
- The broad-query guard skipped any regex, including one the engine had just built from a literal (the bracket rewrite, and now `ignore_case`): `-i fn` on a 60k-file index would have scanned unguarded. The guard now judges the original literal (`QueryFilter.rewritten_from`).
- `search_regex` in `mode: "count"` dropped `warnings` and `hint`; it now reports them like `search_code` does.
- **`rfx query 'unwrap()'` (and `--count`, `--json`, `--paths`, `rfx serve`) returned a silent `0`** for every whole-identifier pattern containing `( ) [ ] { } < >` — `unwrap()`, `#[derive(`, `RealmId::nil()`, `-> Result<` — with no warning and `total_is_exact: true`, the exact "confident zero" the 1.7.2 changelog said was fixed. It was fixed only in the MCP handlers. The rewrite (escape, run as a regex, say so) now lives in `QueryEngine::search_with_metadata`, so every surface gets the same answer: `warnings[]` in JSON (also on the `--count --json` object), `Warning:` on stderr in plain and `--paths --json` modes. The zero-result substring hint (`0 whole-identifier matches; 89 substring matches — pass contains:true (--contains on the CLI)`) is now printed by the CLI too, as `hint` in JSON and `Hint:` on stderr. `--regex`, `--contains`, `--symbols`, `--kind` and `--ast` are never rewritten. `tests/cli_query_bracket.rs` drives the real binary and checks the CLI and MCP counts agree on every pattern.
- Symbols read from the cache carry the file's language. `SearchResult.lang` is `#[serde(skip)]`, so every cached symbol deserialised with the default language (`rust`) and `--symbols --json` reported `"language": "rust"` for a TypeScript class. Hidden in the test suite until now because `git rev-parse` inside `tests/corpus` named the repo's branch while the indexer had recorded `_default`, so the cache never hit there.
- Symbol cache reads verify the content hash. `INSERT OR REPLACE` keys on `(file_id, file_hash)`, so a changed file kept its old-hash row beside the new one, and the batch read (which ignored the hash) could serve a changed file its pre-change symbols.

## [1.7.2] - 2026-09-22

Fixes four defects found by a field test of the `rfx mcp` server against ripgrep on a
480k-line, 1027-file repo. Three of them returned a **wrong answer** with
`status: "fresh"` and `can_trust_results: true` — the worst failure shape for an AI
consumer, which does not retry but concludes "no callers" and acts on it.


### ⚠️ Breaking


- `IndexWarning.files_modified` is now a list of paths (`Vec<String>`), not a count (`u32`). It is joined by `files_added`, `files_deleted`, `changed_count` and `truncated`. A count told a caller something was wrong without saying what, so the only safe reaction was to distrust everything.

- A stale index now always reports `can_trust_results: false`. Staleness includes uncommitted working-tree changes, so this fires in ordinary edit-then-search loops. It means "these results may be incomplete", not "this call failed".

- `check_index_status` and search warnings advise `index_project`, not `rfx index`. An agent cannot run the CLI.

- The `language` field serializes **lowercase** (`"rust"`, not `"Rust"`). This was always the behaviour; `CLAUDE.md` documented it wrongly.


### Added


- `contains: true` on `search_code`, `count_occurrences`, `list_locations` and `find_references` — substring matching, like `grep -F`. Literal search matches whole identifiers by default, which was undocumented and had no MCP switch: `verify_csrf` returned 0 against ripgrep's 89, because every hit was `verify_csrf_form_field`.

- A zero-result search now carries a `hint` naming the substring count: `"0 whole-identifier matches; 89 substring matches — pass contains:true"`.

- Plain-text tier: `md mdx txt yaml yml toml json proto html htm sh bash ini cfg sql graphql` are indexed for full-text search. Trigram-only — no symbols, no AST, no dependency analysis. Select with `--lang text`, exclude with `exclude_text: true`, disable with `[index] text_tier = false`. Lock files are never indexed. Previously `count_occurrences` over `*.md` returned 0 against ripgrep's 3425.

- `check_index_status` reports `files_modified`, `files_added`, `files_deleted` and `changed_count` as paths.

- `cache::open_meta_db`, which applies `busy_timeout=5000`, `journal_mode=WAL` and `foreign_keys=ON` to every meta.db connection. `REFLEX_SQLITE_JOURNAL=delete` opts out of WAL on network filesystems.

- `ReflexError::SymbolIndexingInProgress` and `ReflexError::CacheVersionMismatch`.

- `meta.db` records `writer_version` and `writer_git_sha`, replacing the `cache_version` row that nothing read.

- `REFLEX_FRESHNESS_TTL_MS` (default 1000) bounds the cost of the working-tree check; `REFLEX_ALLOW_SCHEMA_REBUILD=1` bypasses the version guard.


### Fixed


- **Symbol indexing no longer uses gigabytes of memory on minified files.** `rfx index-symbols-internal` reached 34.4 GiB RSS and ran 3m55s on a 1027-file repo. `extract_preview` bounded previews in LINES with no byte limit; a minified bundle is 1.4 MB on ONE line, so every one of its ~13,843 symbols got a copy of the whole file. Previews are now capped at 512 bytes, the 14 duplicated copies are one shared function, and minified files are detected by bytes-per-line and skipped for symbol extraction only — they stay fully text-searchable. Measured on the same corpus: **15.27 GiB → 0.11 GiB, 38s → 8s**.

- The same unbounded-preview bug on the QUERY path: full-text and regex results returned the whole matched line, which at the 200-result default page size meant ~290 MB of previews per search over a minified file. Now windowed on the match, so a hit deep inside a single-line file still shows its own neighbourhood. `--expand` gets a separate 32 KB ceiling.

- **Two panics on non-ASCII minified content.** `truncate_preview` sliced a raw byte index when a line had no whitespace in its first 100 characters — exactly minified code, which is also where non-ASCII i18n tables live — crashing `rfx query` and the MCP server. `semantic/answer.rs` had the same unguarded slice in three places. The old per-parser previews also underflowed on line 0 and on Vue/Svelte script offsets.

- `symbol_cache::batch_set` cloned every result to blank a field that parsers already leave empty and that the read path overwrites anyway, doubling peak memory for no effect.

- Symbol-indexing status no longer reports a write failure as a parse failure. One failed batch write used to mark its whole batch as failed without decrementing the parsed count, so 27 successes plus one SQLite error read as `parsed_files: 27, failed_files: 27`. `write_failed_files` and `skipped_minified` are now separate, and the error names the count and the first file.

- Working-tree changes are now detected. Freshness compared `git rev-parse HEAD` to the indexed commit and then sampled the mtimes of the first **ten** indexed files — so an edit to any other file, every untracked file, and every deletion reported `fresh`.

- Literal patterns containing brackets no longer return a silent 0. `unwrap()` (ripgrep: 1221), `#[derive(` (1141) and `-> Result<` (2139) all returned 0, because whole-identifier matching wraps the pattern as `\b…\b` and a pattern ending in `)` can never satisfy the trailing boundary. Such patterns are now escaped onto the regex path, with the rewrite reported in `warnings`.

- Deleted files no longer produce ghost hits. `meta.db` was pruned only by `compact()`, which is throttled to 24h and was skipped entirely for the MCP command; the incremental fast path noticed added paths but never deleted ones, so a delete-one-add-one left the file count unchanged and skipped the rebuild.

- No MCP or CLI call surfaces a raw SQLite lock error. The detached symbol pass holds `meta.db` but takes its own lock, so `rfx index` passed the workspace lock gate and then hit `BEGIN IMMEDIATE`, failing for ~4 minutes with `database is locked: Error code 5`. The indexer now asks the pass to yield at its next batch, and reports `symbol indexing in progress (pid N, started HH:MM:SS, 1000/1027 files)` if it does not.

- A cache-format mismatch is no longer treated as corruption. `validate()` runs on every search and bailed on a schema-hash mismatch, which the MCP layer answered by force-rebuilding — so several Reflex versions sharing one `.reflex/` each rebuilt it concurrently. That is the origin of `content.bin is too small`. Readers now degrade with a warning; writers refuse only when a different released version owns the cache.

- Committing already-indexed content no longer leaves the index permanently stale. The incremental fast path skipped the rebuild and therefore never refreshed the recorded commit.

- `list_locations` returns one entry per **match**, as documented. It set `paths_only`, which collapses each file to its first match, so a 20-match pattern returned 8 entries.

- `find_references` count fields reconcile. `pagination.total` 25 / `total_references` 24 / `returned_count` 24 looked like an off-by-one; each now has one meaning and the gap is named `filtered_out`.

- `include_strings` applies in `find_references` count mode, where it was a no-op returning the raw engine total.

- Symbol-indexing progress advances. The `processed % 500 < batch_size` guard was a no-op (`batch_size` was itself 500); batches are now 128 and status is written per chunk, with `pid`, `phase` and `current_file`.

- Stale `indexing.lock` files are reaped by pid liveness rather than a one-hour age rule.

- Reflex no longer treats its own `.reflex/` directory as a source of staleness.


## [1.5.2] - 2026-05-16


### Documentation


- Fix rfx pulse digest → rfx pulse changelog in README

- Remove stale hardcoded test count badge from README


### Fixed


- Move performance tests to separate release-mode CI step

- Resolve all clippy warnings and enable -D warnings in CI

- Commit insta snapshots and fix Windows clippy errors (REF-172)

- Normalize path separators to fix 21 Windows-only test failures (REF-173)

- Make path/home overrides reach storage and dirs lookups (REF-173)

## [1.5.1] - 2026-05-15


### Fixed


- Correct release.toml format for cargo-release

- Restore git-cliff pre-release hook in correct format

- Repair CI failures blocking release

## [1.4.0] - 2026-05-15


### Added


- Add check_index_status MCP tool (REF-107)

- Raise preview truncation to 180 chars and add preview_length param


### Documentation


- Add MCP tool selection decision tree cheatsheet

- Reframe README to reflect CLI-first, not AI-only


### Fixed


- Fix JSON output correctness across query, deps, and analyze

- Detect corrupt trigrams.bin via magic-byte check before skipping rebuild

- Correct singular/plural for result count in TUI (REF-66)

## [1.3.5] - 2026-05-14


### Fixed


- Hardlink issue in pipeline

## [1.3.4] - 2026-05-14


### Fixed


- Dumb symlink issue

## [1.3.3] - 2026-05-14


### Fixed


- Release pipeline

## [1.3.2] - 2026-05-14


### Fixed


- Cargo-dist version issue

## [1.3.1] - 2026-05-14


### Fixed


- Some cargo-dist dependency issues

## [1.3.0] - 2026-05-14


### Added


- Introduce SymbolRef for stable JSON symbol output

- Wire dependencies parameter to list_locations, count_occurrences, search_regex, search_ast


### Changed


- Decompose query.rs into src/query/ submodules


### Documentation


- Add rfx serve threat model and language forward-compat note


### Fixed


- Update reflex-search npm package to fix CVE vulnerabilities

- Broken csharp tests resolved

- Indexing and git workspace issue

## [1.1.3] - 2026-04-27


### Fixed


- Json serialization for mcp

## [1.1.0] - 2026-04-13


### Added


- Add OpenRouter provider support with model fetching and sorting options

- Remove Groq provider and update references to OpenRouter in configuration and documentation

- Enhance LLM response handling with validation and JSON extraction improvements

- Enhance module detection and snapshot analysis with improved descriptions and visibility adjustments

- Implement static site generator with wiki, digest, and map

- Enhance Pulse functionality with LLM narration support for digest and wiki generation

- Add dependency diagram to wiki pages


### Fixed


- Update OpenRouter sort strategy from "speed" to "latency" for API compatibility

## [1.0.4] - 2026-04-07


### Changed


- Streamline language parsing and error handling in CLI and indexer


### Documentation


- Add important setup notes for running commands and gitignore configuration

- Add gitcgr code graph badge

## [1.0.3] - 2025-11-21


### Added


- Update mcp docs to force auto-reindexing and hopefully fixed auto packaging pipeline

## [1.0.1] - 2025-11-21


### Added


- Added auto package publishing for new releases

## [1.0.0] - 2025-11-21


### Added


- Rfx query interactive mode

- Made context full by default and added rfx context to mcp tools

## [0.9.2] - 2025-11-21


### Documentation


- Update README for clarity and accuracy in feature descriptions

## [0.9.1] - 2025-11-20


### Added


- Enhance agentic loop to return query confidence alongside responses

- Semantic query building with external LLMs

## [0.9.0] - 2025-11-19


### Added


- Implement semantic query execution and parsing

- Refactor semantic query generation with project-specific configuration and context extraction

- Massively cleaned up claude.md

- Enhance query execution with count mode and update prompt template for new flags

- Enhance configuration documentation and improve logging levels for cache and semantic query handling

- Update AI provider models and enhance OpenAI request handling for GPT-5 compatibility

- Enhance environment variable handling in tests and update Gemini model defaults

- Add context generation module for AI prompts

- Update default tree depth for --structure option to 1

- Implement agentic semantic query builder with multi-phase workflow

- Enhance agentic mode with additional command options and reporting capabilities

- Enhance regex pattern syntax documentation and clarify flag combinations

- Add support for OpenAI GPT-OSS models with enhanced handling and messaging

- Enhance agentic mode with improved response structure and reporting capabilities

- Add conversational answer generation feature and update CLI handling

- Add context extraction for match results in query handling and answer generation

- Increase token limits to 4000 for Anthropic, Gemini, Groq, and OpenAI providers

- Add termimad for markdown rendering and update provider display with recommendations

- Enhance agentic reporter with spinner support for improved progress visualization

- Implement interactive TUI chat mode for `rfx ask` with message history, input handling, and progress updates

- Enhance Groq API error handling with detailed logging and timeout configuration

- Add bottom padding for message display to improve text wrapping in TUI chat mode

- Add mouse event handling for scrolling in TUI chat mode

- Add text wrapping functionality for message display in TUI chat mode

- Add markdown rendering with consistent prefix for message display in TUI chat mode

- Update wrap_with_prefix to use consistent border colors for message display in TUI chat mode

- Add debug mode to output full LLM prompts and retain terminal history

- Implement API key configuration check and enhance documentation search functionality

- Enhance agentic mode to gather and utilize context for improved answer generation

## [0.8.2] - 2025-11-16


### Added


- Enhance documentation for dependency tracking and semantic query building

- Implement automatic cache invalidation using schema hash

- Implement comprehensive cache corruption detection and validation tests

- Implement cache compaction functionality and CLI commands for manual compaction

- Add cache compaction commands and update documentation for indexing status

## [0.8.1] - 2025-11-16


### Added


- Update documentation for dependency analysis commands and enhance Ruby parser for require statements

## [0.8.0] - 2025-11-16


### Added


- Updated python, go, ts and rust dependency resolution to support monorepos

- Added java, kotlin and ruby monorepo support

- Fixed vue and ts dep resolution

- Add size filtering for island detection

- Refactor dependency analysis API with cleaner command separation

- Enhance dependency analysis commands with pagination and sorting options

- Add analyze_summary tool for quick dependency health overview

- Enhance dependency analysis with file-level grouping and improved output formats

- Refactor search result handling to always use grouped format and improve response structure

- Dependency tracking and analysis


### Fixed


- Tightening up js/ts path resolution

- Enhanced ts/js path resolution for dependencies

- Some updates to pagination for rfx analyze

## [0.7.1] - 2025-11-12


### Added


- Added basic functionality for dependency support

- Dependency resolution across more languages


### Fixed


- Updated some more broken language dependency parsers

- Some more dependency resolution bugfixes

- Refined some regex functionality

## [0.6.0] - 2025-11-11


### Added


- Implemented more mouse support and fixed some syntax highlighting

- Add missing CLI filter options to interactive mode

- Add mouse click support for new filter options

- More UI refinement

- Interactive mode


### Fixed


- Various bugfixes with result list

- Fixed remaining known syntax highligting issues in interactive mode

- More bugfixes

- Accurate mouse click detection for all filter badges

- More ui bugfixes

- Fixed filter display bug

- Rendering bugfixes

- Incorrect file counts in interactive mode

- Fixed background indexing issues

## [0.5.2] - 2025-11-10


### Added


- Added AI suggestions

## [0.5.1] - 2025-11-09


### Fixed


- Random bugfixes

- Switched symbol indexing to use content cache rather than filesystem reads for performance boost

## [0.5.0] - 2025-11-09


### Added


- First swipe at interactive mode, work in progress

- Enhancements

- Loading windows

- Added preflight check to prevent runaway and unbounded queries

- Added early globbing


### Fixed


- Fixed result scrolling

- Removed early filtering performance boost that ended up sacrificing accuracy

- Small optimization to lookups

- Large performance improvement and bugfix with --kind filtering

- Some database refactoring

- Early language filtering

- Speeding up background indexing

## [0.4.2] - 2025-11-07


### Added


- Added many tests and edge cases to symbol search


### Fixed


- Reworking some of the symbol search functionality, bugs remain

- Major fixes to symbol search accuracy

## [0.4.0] - 2025-11-07


### Added


- Lots of json output optimizations to reduce token usage

- Added pagination to prevent breaking context window limits


### Fixed


- Moved pagination to before symbol enrichment to boost performance

- Pagination total count bug

## [0.3.2] - 2025-11-06


### Added


- Fixed attribute support with --kind query

## [0.3.0] - 2025-11-06


### Added


- Added language filter and parallelized --symbol extraction

- Implement word-boundary matching as default search behavior

- Refactored AST query functionality, much simpler now


### Fixed


- Added thread cap for indexing and querying

- Added some missing symbol grammar and added universal ast support, not just for select languages

## [0.2.13] - 2025-11-05


### Fixed


- Cache validation was reading entire files causing 18x slowdown

## [0.2.12] - 2025-11-05


### Added


- Added globbing and build optimizations

## [0.2.10] - 2025-11-04


### Fixed


- Prevent cargo-dist from uploading archives to release

## [0.2.9] - 2025-11-04


### Fixed


- Improve release artifacts with friendly names

## [0.2.7] - 2025-11-04


### Fixed


- Correct release workflow

## [0.2.6] - 2025-11-04


### Fixed


- Trying more release fixes

## [0.2.5] - 2025-11-04


### Fixed


- Another release pipeline fix

## [0.2.4] - 2025-11-04


### Fixed


- Update the release pipeline

## [0.2.3] - 2025-11-04


### Fixed


- Bump version

## [0.2.2] - 2025-11-04


### Fixed


- Bumped version v0.2.2

## [0.2.1] - 2025-11-04


### Fixed


- Lots of general bugfixes

- Removed zip archives from releases v0.2.1

## [0.2.0] - 2025-11-04


### Added


- Add cross-platform binary distribution with cargo-dist

## [0.1.2] - 2025-11-03


### Fixed


- Use default GITHUB_TOKEN and correct repository URL

## [0.1.1] - 2025-11-03


### Fixed


- Correct release-plz GitHub Action reference

- Correct release-plz.toml configuration format

- Remove rfx symlink to fix release-plz

## [0.1.0] - 2025-11-03

