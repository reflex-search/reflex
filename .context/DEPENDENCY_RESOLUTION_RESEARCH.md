# Dependency resolution research

How imports become graph edges, why package-based languages were nearly absent from the
graph until 2.1.0, and what replaced the old resolvers. Branch
`fix/package-import-resolution`, 2026-09-30. All numbers are from rfx 2.1.0 (before)
and that branch (after), on scratch copies of the corpora, one machine.

## Trigger

An agent asked Reflex for "islands" in Kubernetes. It got 27,313 islands and 27,431
unused files, and presented 7 multi-file islands as structure. They were accidents of
file names: the Go resolver turned `k8s.io/kubernetes/pkg/kubelet/server` into the one
file `pkg/kubelet/server.go`.

## The measure

The measure is the share of **internal** imports that reach an indexed file. Run it with
a read-only sqlite query over `.reflex/meta.db`, grouped by `files.language`. After the
change, "reach" means a row has `resolved_file_id` set, or its `resolved_package` has a
member other than the importer. `DependencyIndex::internal_resolution_by_language` is
the same query, so `analyze` reports it.

**Search is not affected.** On 2026-09-30, 17 searches over 7 repos were checked:
whole-identifier, `--contains`, `-i` and `--regex` on tokio, django, react, dotnet,
neo4j, laravel and rails. Every `--count` was equal to `rg -c`. `--count` counts lines,
not matches.

## Before → after

Each row is the same corpus copy, indexed fresh by each binary.

| Corpus | Language | Resolved, 2.1.0 | Resolved, branch | Islands | Unused files |
|---|---|---|---|---|---|
| kubernetes | Go | 84 / 52,472 (0.2 %) | 48,997 / 48,997 (100 %) | 27,303 → 1,368 | 27,371 → 4,802 |
| neo4j | Java | 356 / 59,658 (0.6 %) | 58,926 / 59,658 (98.8 %) | 11,423 → 655 | 11,753 → 1,682 |
| dotnet/runtime | C# | 281 / 23,051 (1.2 %) | 18,911 / 23,051 (82.0 %) | 55,938 → 16,346 | 57,759 → 14,989 |
| django | Python | 1,662 / 8,673 (19.2 %) | 8,672 / 8,673 (100 %) | 4,327 → 789 | 2,919 → 416 |
| ktorio | Kotlin | 1 / 15 | 15 / 15 | | |

Notes on the table:

- **Kubernetes Go:** the internal count fell from 52,472 to 48,997. The other 3,475
  imports belong to no module of the repo (`k8s.io/klog`, `k8s.io/utils`), so they are
  now External.
- **File-based languages are unchanged:** TS/JS 91–100 %, Rust 86 %, Zig 100 %, Ruby
  67 %, PHP 58 %, C/C++ 64 %.
- **Django JavaScript** is 13 / 545 (vendored xregexp sources). It now gets the
  low-resolution warning.

Costs, Kubernetes:

| | 2.1.0 | branch |
|---|---|---|
| `rfx index` | 6.0 s | 6.2 s |
| `rfx analyze` | 0.0 s | 2.2 s |
| meta.db | 58 MB | 65 MB |

On dotnet, both binaries took between 37 and 50 s to index. The variation came from the
symbol pass of the previous run still using the CPU, not from either binary.

## Why each resolver failed

Each resolver produced ONE guessed path per import, and `resolve_import` made one
`PathResolver` lookup (`src/dependency_resolve.rs`).

- **Go.** The resolver returned only `<sub>.go`. Its second candidate,
  `<sub>/<pkg>.go`, came after `candidates.into_iter().next()`, so it was never
  tried. Modules matched with `starts_with`, with no `/` boundary. The first module in
  directory order won, so `k8s.io/apiserver` could strip to `server/...` under
  `k8s.io/api`. Reclassify also marked any same-domain import as Internal (all of
  `k8s.io/*`).
- **Java.** The package name was the first `<groupId>` in a `pom.xml`. In neo4j every
  module is `org.neo4j`, so every import bound to the first module in walk order. The
  resolver then guessed `<that module>/src/main/java/<pkg>/<Cls>.java`. Wildcards became
  `a/b.java`.
- **Kotlin.** The same as Java, but with `src/main/kotlin` only.
- **C#.** The resolver turned `A.B` into `A/B.cs`. A `using` names a namespace, which is
  not a file.
- **Python.** The resolver tried only `a/b.py`, never `a/b/__init__.py`. With the package
  at the repo root, the path started with `/`. `normalize_path_for_lookup` then fell
  back to a filename suffix match, which was usually ambiguous. Ambiguous meant `None`.

## Design: package keys, expanded when the graph is read

```
file_dependencies.resolved_package  -- go:<dir> | jvm:<package> | cs:<namespace>
file_dependencies.resolved_member   -- a JVM class or top-level name; NULL = whole package
package_members(package, member, file_id)   -- per-file fact, ON DELETE CASCADE
VIEW import_edges(dep_id, src, dst, import_type, package)
```

- **Membership.** A file's membership is written when the file is extracted, through
  `DependencyWriter::replace_members`.
  - Go: the file's directory, unless it is a `_test.go` file.
  - Java and Kotlin: the `package` line, plus the file stem and every column-0
    top-level name.
  - C#: every namespace the file declares, read in the same parse as the usings.
- **Incremental updates stay correct.** An import's key depends only on its text and the
  module config. A config change already forces a full run through
  `RESOLVER_DIGEST_KEY`. Adding, deleting or moving a member file changes only its own
  `package_members` rows, so `reresolve` skips rows that have a package key. Tests:
  `incremental_add_and_delete_go_file_in_package_matches_full_build` and
  `changing_package_line_moves_edges_incrementally`.
- **Old caches.** `CREATE TABLE IF NOT EXISTS` does not add columns.
  `migrate_dependency_columns` adds them before the new index is created. Without it,
  the first update of a 2.1.0 cache failed: "no such column: resolved_package".
- **The view.** `import_edges` is dropped and recreated on every schema init. A view
  holds no data, and `IF NOT EXISTS` would keep an older definition.

### Rejected

- **One row per target file.** On Kubernetes that is about 420k rows instead of 52k
  (8.6 files per import on average; the largest package has 206 files). `reresolve` can
  only UPDATE one value per row, so the rows would go stale when a file is added to a
  package.
- **A single representative file per package.** The other files of the package would
  show up as unused.
- **A cap on fan-out.** It drops edges and says nothing.
- **Classifying C# usings by the namespaces the repo declares.** Classification runs
  before any other file's namespaces are known. Instead, the rate leaves out usings
  whose root namespace no file declares (NuGet packages).

### Graph rules that came with it

- **Hotspots** count distinct importers (`COUNT(DISTINCT src)`).
- **Go package siblings** are one unit for islands and unused files. A `package main`
  file such as `flags.go` beside `main.go` is not unused.
- **Cycles** leave out whole-namespace C# edges. As file edges they produced 11,130
  cycles on dotnet/runtime; with this rule the count is 82 (2.1.0 reported 89).
- **The cycle and island searches** are iterative, with the same visit order as before.
  A real Go or Java graph is thousands of files deep.
- **Text, lock and generated files** are not graph nodes.
- **The warning** fires for a language with at least 100 internal imports and under
  50 % of them resolved (`LOW_RESOLUTION_*` in `src/dependency.rs`).

## Vendored code (2026-10-01)

**Trigger.** After the package fix, an agent reported 577 Kubernetes islands, 558 of them
in `vendor/`, and called them "normal". Kubernetes commits `vendor/` (5,247 tracked files,
`vendor/modules.txt`). Project code imports vendored packages 7,457 times, all External
and unresolved, so 0 edges reached `vendor/`. Each vendored Go package (a sibling unit)
was an island. A repo that gitignores `vendor/` has none of this: Reflex respects
`.gitignore`, so it only meets vendored code a repo commits.

**Decision (user, 2026-10-01): searchable, not in the graph.** Vendored files stay in the
trigram index (ripgrep searches them). They are not graph nodes, and imports of them stay
External. The result is the graph of the same repo with `vendor/` gitignored.

Rejected:
- **Leave vendored code out of the index.** It breaks ripgrep parity; on Kubernetes that
  is 19 % of the indexed files. `[index] exclude` already does it for a user who wants it.
- **Link imports into vendored files.** It needs a resolver per ecosystem (Go
  `modules.txt`, Composer autoload, Node `package.json`, Cargo, gem lib paths,
  site-packages, Zig, C include paths). The gain is `deps --reverse` on a library file;
  a search for the import string (`"k8s.io/klog/v2"`) answers the same question. Hotspots
  and islands would need vendored nodes hidden anyway.
- **Directory names for every language.** Kubernetes `third_party/forked/` is Go code the
  module imports by its own path. Go, PHP, Rust and Ruby define vendoring with a marker,
  so they get marker rules only; Java and Kotlin get only `third_party` names, because a
  package named `external` or `vendor` is common.

**Rules** (`src/vendor.rs`, in order): `[index.vendored] patterns`; marker roots (Go
`vendor/modules.txt`, `vendor/composer/installed.json`, `.cargo-checksum.json`,
`pyvenv.cfg`, `build.zig.zon` `.path` dependencies); dependency directories
(`node_modules`, `bower_components`, `site-packages`, `dist-packages`,
`ruby/<version>/{gems,specifications,...}`); per-language names (`vendor_dir_names`).
- `files.vendored` is set by `refresh_vendored` (`src/indexer.rs`): every row when
  `full_deps`, else the written rows. Markers are resolver configs; their paths (not
  bytes: `go mod vendor` rewrites `modules.txt`) and the patterns are in the digest.
- `.cargo-checksum.json` is a dotfile the config walk skips: it is found by a stat beside
  each `Cargo.toml`.
- Configs under a marker root or dependency directory are dropped. Before, a vendored
  `Cargo.toml` made its crate Internal (`use serde::…` resolved to a wrong `src/de.rs`),
  and a vendored gemspec made `require 'rack'` Internal.
- `vendored_file_count` counts code files only (`modules.txt` is a vendored text file).

**Measured** (branch before → after, same copies, release builds):

| Corpus | Vendored code files | Islands | Unused files | Notes |
|---|---|---|---|---|
| kubernetes | 4,241 | 1,368 → 530 | 4,802 → 579 | 838 islands were all-vendored; Go 48,997/48,997 still |
| dotnet/runtime | 1,052 | 16,346 → 16,087 | 14,989 → 14,440 | `src/native/external/`; 155 vendored hotspots gone |
| django | 63 | 789 → 726 | 416 → 355 | admin `static/admin/js/vendor/`; the JavaScript warning (13/545) was vendored xregexp and is gone |
| laravel-immutable-model, `vendor/` committed | 7,861 | 7,907 → 47 | 7,860 → 1 | PHP rate 71/12,431 → 71/436 (the rest was vendored code) |
| tokio + `cargo vendor` | 7,982 | 2,054 → 110 | 1,280 → 155 | cycles 387 → 51; every answer identical to plain tokio |
| tokio, react, rails | 0 | unchanged | unchanged | no row changed |

- On every corpus, no project file's unused, island, hotspot or cycle answer changed,
  except in tokio + `cargo vendor`: 5 hotspot counts fell by 1 (edges from vendored
  crates into tokio) and one false cycle went (`signal/mod.rs` ↔ `signal/windows.rs`,
  made by the vendored-crate misclassification; plain tokio never had it).
- `rfx analyze` on Kubernetes: 3.90 s → 4.03 s on a loaded machine (2.2 s on 09-30); the
  view joins `files` twice. meta.db 65 → 69 MB.

## Resolver fixes found by the vendor work (2026-10-01)

Measured with the vendor-commit binary (`9348c87`) and the final one (`c4614f3`), each
on a fresh copy of the corpus.

| Corpus | Language | Resolved before | Resolved after | Edges | Islands | Unused files |
|---|---|---|---|---|---|---|
| tokio | Rust | 1,185/1,370 (86.5 %) | 1,440/1,593 (90.4 %) | 1,393 → 1,648 | 110 → 68 | 155 → 150 |
| tigerbeetle | Zig | 489/489, 646 External | 1,118/1,118, 17 External | 775 → 1,408 | 107 → 48 | 152 → 57 |
| django | Python | 8,672/8,673 | same | 8,684 → 10,145 | 726 → 721 | 355 → 330 |
| rails | Ruby | 373/555 (67.2 %) | 2,800/2,883 (97.1 %) | 429 → 2,856 | 3,115 → 1,689 | 1,435 → 712 |
| laravel | PHP | 5,647/9,763 (57.8 %) | 7,232/7,315 (98.9 %) | 5,647 → 7,232 | 630 → 427 | 518 → 420 |
| dotnet/runtime | C# | 18,911/23,051 (82.0 %) | 19,286/21,760 (88.6 %) | +1,640 | 16,087 → 16,066 | 14,440 → 14,429 |
| kubernetes, neo4j, ktorio, react, vuejs | | | unchanged | | | |

What each was:
- **A rate can hide a gap.** Zig (489/489) and Ruby (98.9 %) looked complete while
  most imports were classified External: the rate counts Internal imports only. Zig
  sibling `@import("x.zig")` and Ruby `require "active_support/..."` were the gap.
- **`canonicalize()` in resolvers** read the disk relative to the process's working
  directory. Under `rfx index` (cwd = root) it returned an absolute path that
  `normalize_path_for_lookup` cut at the first `src`/`app`/`lib`, or reduced to the
  file name; in-process (tests, `rfx mcp` started elsewhere) every relative include
  failed. Now `fold_path` folds `.`/`..` lexically.
- **The suffix fallback** matched across segments (`a.h` = `lib/xa.h`). Made
  segment-aware, it turned a near-miss into a wrong answer: `from django import
  forms` tried `django.py` first and found `django/template/backends/django.py`
  (98 django edges moved). Candidates are exact paths now; only C/C++ keep the suffix
  fallback, in place of an include-path search. Ruby had depended on it: `require
  "rails/command"` is in railties, so every gem's `lib/` is a candidate (Ruby's load
  path).
- **C# member keys.** `using static A.B.C` / `using X = A.B.C` name `C` in `A.B`. A
  file lists `(cs:A.B, C)` for each type it declares in `A.B` and for a declared
  `A.B.C`, so one key covers a type and a namespace. A whole-package import matches
  only `""` rows (`m.member = COALESCE(d.resolved_member, '')`), else `using A.B`
  would reach every sub-namespace; JVM files write a `""` row for that.
- **Python submodules** are expanded in the `import_edges` view (`json_each` over
  `imported_symbols` of a row that resolved to `__init__.py`), so a submodule added
  later needs no re-extraction.

## Swift (2026-10-26, 2.2.0 + main)

Swift had no import extraction: `extract_imports` fell to `_ => Vec::new()`, so
`get_dependencies` on a `.swift` file returned `[]`, and `analyze --unused` listed every
Swift file. This build has no tree-sitter grammar for Swift (the symbol parser is
disabled), so `src/parsers/swift_imports.rs` reads the text.

- **Extraction.** A byte lexer marks comments (nested `/* */`), string literals
  (`"…"`, `"""…"""`, raw `#"…"#`, interpolations with nested strings) as non-code. Each
  line of what is left is split on `;` and matched against
  `attributes? access-level? import kind? Module(.Name)*`. `#if canImport(X)` is not an
  import; the `import X` inside the `#if` is (static, like the other languages).
- **Classification.** A toolchain module, Apple SDK framework or SDK C module
  (`zlib`, `C.os.lock`) is Stdlib. `@testable import` is Internal: only a module the
  workspace builds can be one. Everything else is External until `reclassify` finds a
  workspace target of that name (which wins over the SDK list).
- **Targets.** `Package.swift` is a resolver config. `parse_package_swift` finds each
  `.target` / `.executableTarget` / `.testTarget` / `.macro` / `.plugin` /
  `.systemLibrary` whose first argument is `name:`, with its own `path:` (at depth 1 of
  the call) or SwiftPM's default directory. A target call inside another call is a
  dependency (`dependencies: [.target(name: "Core")]`), not a definition. A
  `Package.swift` under a vendored directory (`Pods/`, `Carthage/`, now in
  `vendor_dir_names(Swift)`) is dropped, so a Carthage checkout of Alamofire does not
  make `import Alamofire` Internal.
- **Resolution.** `import Core` → the target named `Core` in the nearest
  `Package.swift` above the importer, else the first one found (a local package
  dependency) → package key `swift:<target dir>`. Membership: a `.swift` file is a
  member of the deepest target directory above it (`ResolverContext::package_members`
  now reads the configs; a `Package.swift` change already forces `full_deps`).
- **Graph rules.** A target compiles as one unit, so `sibling_groups` covers
  `swift:%` keys like Go packages. Files of executable, test, plugin and macro targets
  get a second member row `@entry`, which no import names (the view joins on
  `member = COALESCE(resolved_member, '')`); `find_unused_files` treats them as entry
  points, because the `@main` file need not be `main.swift`. `main.swift`,
  `Package.swift`, `Package@swift-*.swift`, `Tests/` and `*Tests.swift` are entry points
  by path.

| repo (shallow clone, 2026-10-26) | Swift files | internal resolved | stdlib | external | unused Swift files, main → this |
| --- | --- | --- | --- | --- | --- |
| Alamofire | 101 | 45/45 | 144 | 0 | 101 → 7 (Xcode example apps) |
| swift-argument-parser | 171 | 161/161 | 110 | 0 | 171 → 3 (`Plugins/GenerateCommon`, no target) |

On main (`b5963c1`) neither repo has a single Swift dependency row.

Alamofire's target uses `path: "Source"`; its Xcode example app's `import Alamofire`
resolves to the root package's target.

### Rejected

- **A member row for every directory above a Swift file** (`swift:<d>` for each `d`),
  so that membership would not need the configs. Resolution worked, but grouping by key
  for unused files and islands merged every target under `Sources/` into one unit.

### Not done

- **Xcode projects** (`.xcodeproj`, no `Package.swift`) have no targets: their module
  imports stay External, and `@testable import App` is Internal but unresolved.
- **`Package@swift-X.Y.swift`** manifests are not parsed; `Package.swift` is.
- **SwiftPM's other default source directories** (`Source/`, `src/`, `srcs/`) are not
  tried; `path:` covers them.

## `analyze`: the graph read once (2026-12-12, 2.6.0+5e4296f → `perf/analyze-edges-once`)

Kubernetes (`ef274e86`, 27,386 files, 419,697 `import_edges` rows, 8,515 imported files).
What the summary cost, read with Python's `sqlite3` on the same meta.db:

| step | time |
|---|---|
| `SELECT src, dst FROM import_edges` (the view alone) | 0.54–0.61 s |
| cycles' `load_edges` (view + 2 `files` joins + sort) | 0.93 s |
| islands' `load_edges` (sorted by walk position) | 1.23 s |
| hotspots' `GROUP BY dst, COUNT(DISTINCT src)` | 1.06 s |
| unused's `SELECT DISTINCT dst` | 0.62 s |
| unused's barrel walk: one connection per imported file (8,515) | 1.45 s |
| `package_members` sibling groups, `files` lists | 0.01 s each |

So the summary read the view four times and opened 8,515 connections. Now
`DependencyIndex::import_graph()` (`ImportGraph`) reads the view once, with `dep_id`
and the cycle filter as a column, takes walk positions from one `files` scan
(27k rows) instead of joins, and loads `file_exports` once for the barrel walk. Cycles,
hotspots, unused and islands sort and filter that list in memory, in the order their
SQL used. The single-analysis methods build the same graph for one answer.

Tried, not kept: `CROSS JOIN` in the view to stop SQLite from building an automatic
index on the subquery (0.70 → 0.53 s per read). It would make a point lookup
(`WHERE dst = ?`, `get_dependents`) scan the whole view.

Median of 5 alternating runs, `--no-update`, load average 7.5–8.2 on 12 cores (other
builds running):

| command | before | after |
|---|---|---|
| `rfx analyze --json` | 4.46 s | 0.73 s |
| `rfx analyze` | 5.59 s | 0.71 s |
| `--circular --json --all` | 0.68 s | 0.62 s |
| `--hotspots --json --all` | 1.00 s | 0.64 s |
| `--unused --json --all` | 1.77 s | 0.57 s |
| `--islands --json --all` | 1.25 s | 0.74 s |
| MCP `analyze` summary (one call) | 4.23 s | 0.71 s |

`rfx analyze --json` with the freshness check: 0.76 s. About 0.55 s of what is left is
the view itself. Output: 15 `rfx analyze` shapes (summary in 4 formats, each kind in
JSON and text, `--min-dependents`, island-size bounds) byte-identical on Kubernetes and
on this repo, each binary on an index it built; the MCP `analyze` kinds identical apart
from the stale-index warning.

## Rust crate roots and groups, the Python stdlib (2026-12-14, 2.8.2 → `fix/import-resolution`)

Three gaps found while checking 2.8.2 (`fix/import-forms` had split Rust groups into
rows). Each corpus copy indexed fresh by each binary (release builds of `98e5bc7` and
the branch), 2026-12-14.

| corpus | measure | 2.8.2 | branch |
|---|---|---|---|
| tokio | Rust internal resolved | 1,464 / 1,654 (88.5 %) | 1,504 / 1,654 (90.9 %) |
| | `crate::` / `super::` resolved | 702 / 747, 22 / 152 | 744 / 747, 20 / 152 |
| | Rust `import_edges` rows | 1,671 | 1,817 |
| | cycles, islands, unused | 43, 67, 143 | 42, 51, 138 |
| ripgrep | Rust internal resolved | 163 / 326 (50.0 %) | 240 / 326 (73.6 %) |
| | `crate::` / `super::` resolved | 101 / 181, 2 / 58 | 180 / 181, 0 / 58 |
| | Rust `import_edges` rows | 243 | 320 |
| | cycles | 10 | 26 |
| rich | Python stdlib / external rows | 355 / 551 | 408 / 498 |
| click | Python stdlib / external rows | 194 / 149 | 284 / 59 |

- **`crate::Item`** (tokio-stream's `use crate::Stream;`): `resolve_rust_use_to_path`
  now returns every candidate, most specific first, and the index decides (the first
  indexed). The candidates of `crate::a::b::X` are `a/b/X.rs`, `a/b/X/mod.rs`, `a/b.rs`,
  ..., then `lib.rs`, `main.rs`. It used to check the disk and return one path, so on
  a case-insensitive file system `src/Error.rs` "existed" beside `src/error.rs`.
- **The crate root** is the nearest directory above the file, within its package, with
  a `lib.rs` or `main.rs` (`bind::rust::crate_module`'s rule). It was always the
  package's `src/`, which ripgrep's binary (`crates/core/main.rs`, `[[bin]] path`)
  does not have. Each file directly in a Cargo target directory (`src/bin/`,
  `tests/`, `examples/`, `benches/`) is its own root, modules beside it: the climb
  from `src/bin/` stopped at `src/lib.rs`, so a bin's `crate::Item` reached the
  library (review, 2026-12-14). `build.rs` gets candidates under `src/` and no root.
- **Rows that moved.** ripgrep: 80 rows gained a file, 38 of them in `crates/core/`, 30
  reaching a crate root file and 12 in `tests/` reaching a sibling module
  (`tests/json.rs`'s `crate::hay` is `tests/hay.rs`); tokio: 45, all reaching a crate
  root. No row changed
  its target. 3 ripgrep and 5 tokio rows lost theirs: each reached the importing file
  itself (`use super::escape;` in `escape.rs`'s `mod tests`, `use
  crate::runtime::tests::NoopSchedule;` in `runtime/tests/mod.rs`). The importing file
  now ends the candidate list, so such a path reaches no file, not the root above it.
- **New cycles are real.** ripgrep's 16 new cycles are mutual uses that had no edge:
  `globset/src/glob.rs` uses `crate::{Candidate, Error}` from `lib.rs`, which
  re-exports `glob::*`; the core binary's `flags/` modules use each other. Rust allows
  them; `mod` edges stay out of cycles.
- **Groups** (`use crate::parsers::{rust, python};`): a fourth branch of the
  `import_edges` view, like Python's: a row with symbols that resolved to a `.rs`
  file reaches `<dir>/<name>.rs` or `<dir>/<name>/mod.rs`, where `<dir>` is the
  directory of a `mod.rs` / `lib.rs` / `main.rs`, else `a/` for `a.rs`. `self` adds
  nothing; an item name matches no file. In the view, so a submodule added or deleted
  later moves the edge with no re-extraction (`rust_group_reaches_the_submodules_it_names`).
  `rfx analyze` on tokio: 33–47 ms (2.8.2) vs 38–48 ms, 5 runs each at load 11.
- **Python:** one sorted list, CPython 3.14.10's `sys.stdlib_module_names` (297, the
  private `_x` modules included), plus 25 modules removed in 3.12 and 3.13. Only an
  Internal import is resolved, and a workspace package's name is checked before the
  list, so no resolution changed: `types` with `[project] name = "types"` stays
  internal. What is left External on rich and click is third-party (`pytest`,
  `typing_extensions`), and rich's own `rich.*` (427 rows: its package name is read as
  `__main__`; fixed 2026-12-16, below).
- **Old indexes.** `src/cache.rs` (the view) moves `CACHE_SCHEMA_HASH` and
  `src/parsers/` moves `EXTRACTION_HASH`: an index from 2.8.2 answers `stale` ("built
  with a different cache format") and the next command rebuilds it (tokio: 0.87 s),
  the same as a fresh build.

### Rejected

- **`super::Item` falling back to the parent module.** It cannot be told from the same
  line in `mod tests { }`, which names the file itself: tokio has 58 such unresolved
  rows at column 0 (right) and 72 indented (mostly wrong), ripgrep 1 and 55. Fixing it
  needs each row's inline-module path stored (TODO.md).
- **One extra row per submodule a group names.** `rfx deps` shows rows as written; the
  view keeps one row and reaches several files, as Python's does.

## Rust `mod` files, Python package names (2026-12-16, main after 2.8.3 → `fix/mod-decl-and-python-package`)

Two gaps left by the 2026-12-14 round. Each corpus copy indexed fresh by each binary
(release builds of `46036cd` and the branch), 2026-12-16; tokio `ab3ff69c`, ripgrep,
rich `6ac483c`, click `cf19179` (the same clones as above).

| corpus | measure | main (2.8.3) | branch |
|---|---|---|---|
| tokio | Rust `mod` rows resolved | 207 / 281 | 281 / 281 |
| | Rust internal (`use`) resolved | 1,504 / 1,654 | 1,504 / 1,654 |
| | Rust `import_edges` rows | 1,817 | 1,891 |
| ripgrep | Rust `mod` / internal resolved | 80 / 80, 240 / 326 | unchanged |
| rich | Python stdlib / external / internal resolved | 408 / 498 / 351 | 408 / 70 / 779 |
| | Python `import_edges` rows | 360 | 803 |
| click | Python external / internal resolved / internal unresolved | 59 / 197 / 135 | 57 / 334 / 0 |
| | Python `import_edges` rows | 203 | 340 |

- **`mod x;` in `a.rs`** is `a/x.rs` or `a/x/mod.rs` (rustc's rule for a non-mod-rs
  file); beside the file only for a `mod.rs`, `lib.rs`, `main.rs`, the package's
  `build.rs` and each file directly in a Cargo target directory
  (`parsers::rust::module_dir`). 42 of tokio's 74 unresolved rows (tokio-stream's
  `stream_ext.rs` and its 30 combinators, `fs/file.rs`'s `mod tests;`, ...).
- **Inline modules and `#[path]`:** the extractor walks the tree (a stack, not the
  old query) and writes a row's path from the file's module: `mod support { mod
  io; }` is `support::io` (28 rows in tokio's `tests/*.rs`), `#[path =
  "windows/sys.rs"] mod imp;` is `windows/sys.rs` (4 rows in `signal/windows.rs` and
  `process/mod.rs`). `resolve_rust_mod_to_path` reads both; `import_candidates`
  chooses it by the row's type, so `reresolve` (an incremental update) now passes
  the stored type (it passed Internal for every row).
- **Rows that moved.** tokio: 74 rows gained a file (42 below a stem, 28 inline, 4
  `#[path]`); one changed its target: `runtime/tests/loom_multi_thread.rs`'s
  `mod queue;` reached `runtime/tests/queue.rs`, `runtime/tests/mod.rs`'s own
  `mod queue;`, and now reaches `loom_multi_thread/queue.rs`. No `use` row moved on
  tokio or ripgrep. `rfx analyze` on tokio: 22–24 ms both, rich 16–18 ms, click
  14–15 ms (5 runs each); `rfx index` on tokio from scratch 0.59–0.79 s (main) vs
  0.55–0.59 s, 3 runs each at load 4.
- **`self::x` in `a.rs`** looks in `a/` first, then beside `a.rs` as before: a
  `self::` path also names what the module imported (tokio-util's
  `delay_queue.rs`: `use crate::time::wheel::{self, ...}` then `use
  self::wheel::Stack;`, 3 rows that keep `time/wheel/mod.rs`). No `self::` row moved.
- **Python names.** `setup.py`'s first line with `name` and `=` was rich's `if
  __name__ == "__main__":`. Now only a `name=` argument (the regex wants `name` as a
  whole word, then `=` and a quote) and never `__main__`; `pyproject.toml` is parsed
  as TOML (`[project] name`, else `[tool.poetry] name`), `setup.cfg` reads the key
  `name` only (`namespace =` matched). A distribution's `-` is `_`.
- **Python package directories.** Each directory with an `__init__.py` beside a
  config file or in its `src/` is a package of the project (`package_dirs`), with
  its own import root: click's `src/click` (the 135 unresolved `click.*` rows: the
  candidates were `click/x.py`, and only C/C++ falls back to a suffix), rich's
  `rich/`, `tests/`, `benchmarks/`. The package list is in the resolver digest, so a
  new `pkg/__init__.py` re-resolves every file, an incremental update included
  (`a_package_directory_added_later_is_the_projects` fails without it). When two projects have a package of
  one name, an import reaches its own project's first (`PythonPackage::project`).
  rich: 428 rows gained a file (427 `rich.*`, `benchmarks`); click: 137 (135
  `click.*`, 2 `complex.cli` in `examples/complex/`). No row changed its target; no
  stdlib row moved.
- **Old indexes.** `src/parsers/` and `src/dependency_resolve.rs` move
  `EXTRACTION_HASH`: an index from main answers `stale` ("built with a different
  cache format") and the next command rebuilds it (rich: checked, same rows as a
  fresh build).

### Rejected

- **A `mod` beside a non-mod-rs file as a fallback** (for a crate root with another
  name, `[lib] path = "src/rg.rs"`). No tokio or ripgrep row needs it, and while
  `a/x.rs` is missing (not written yet, not indexed) the sibling `x.rs` is another
  module: the fallback made that edge in a test (`tests/dependency_graph.rs`). Such
  roots need the manifest's target paths (TODO.md).

### Still open (TODO.md)

- **A `mod` inside a macro call has no row:** 209 `mod x;` lines in tokio
  (`cfg_time! { mod x; }`): the macro body is a token tree. ripgrep: 0.
- An inline module's own `#[path]` (moves the directory of the modules in it); a
  crate root named other than `lib.rs` / `main.rs` outside a target directory.

## Open (see TODO.md)

- **C#:** 18 % of dotnet's internal usings do not resolve. Causes: `using static A.B.C`
  (a type, keyed as a namespace), aliases (stored as two rows), and `global using`
  (untested).
- **Other file-based languages:** PHP 58 %, Ruby 67 % and C/C++ 64 % were not
  investigated.
- **`rfx snapshot diff`:** hotspots and islands have been empty since stable ids. This is
  unrelated to this change, and found during it.
