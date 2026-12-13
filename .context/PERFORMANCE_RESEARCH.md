# Performance Research & Baselines

> Every section is dated. Only the 2026-09-22/23 sections describe the current (2.0.x)
> index format; earlier numbers predate `trigrams.bin` V4 and the WP1–WP7 rounds.

## Criterion Benchmark Baseline (2026-05-13) — pre-2.0, historical

Measured on the `feature/code-quality-refactor` branch.
Run with: `cargo bench --bench trigram_bench`

### trigram_extraction

Measures raw trigram extraction throughput from a 10 KB synthetic Rust source.

| Variant | Min | Median | Max |
|---------|-----|--------|-----|
| `no_locations_10kb` | 7.619 µs | **7.698 µs** | 7.783 µs |
| `with_locations_10kb` | 15.99 µs | **16.20 µs** | 16.47 µs |

**Takeaway**: Adding location tracking roughly doubles extraction cost (~2×), which is acceptable since it is only triggered during indexing, not queries.

### posting_list_intersection

3-trigram intersection across a synthetic 10 K-file index. Pattern `"abcde"` generates
`abc`→5 000 entries, `bcd`→5 000 entries, `cde`→5 000 entries; expected result ~2 500 files.

| Variant | Min | Median | Max |
|---------|-----|--------|-----|
| `3gram_10k_files` | 2.758 ms | **2.840 ms** | 2.934 ms |

**Takeaway**: Intersection for a 3-trigram pattern against 10 K files costs ~2.8 ms. The HashSet-based
implementation allocates once per list pair; see `Algorithmic complexity` lens. Large posting lists
from high-frequency trigrams (e.g., `" th"`) dominate this cost — use `max_posting_list_entries` to cap.

### index_and_query_roundtrip

Full index build + query on 1 000 synthetic Rust files (10 samples due to I/O expense).

| Variant | Min | Median | Max |
|---------|-----|--------|-----|
| `1k_files` | 776.7 ms | **804.2 ms** | 840.5 ms |

**Takeaway**: Indexing 1 K files costs ~800 ms (dominated by disk I/O and content hashing). This benchmark intentionally deletes the `.reflex/` cache each iteration to simulate cold-index builds.

### symbol_query_tree_sitter

Parses 100 candidate Rust files through tree-sitter to extract symbol definitions.
This simulates the symbol-query hot path when the trigram filter returns 100 candidates.

| Variant | Min | Median | Max |
|---------|-----|--------|-----|
| `100_candidates_rust` | 1.651 s | **1.671 s** | 1.692 s |

**Takeaway**: ~16.7 ms per candidate file for tree-sitter Rust parsing. This confirms the
`Tree-sitter query performance` lens: AST queries are ~1 000× slower than trigram search
(2 µs per trigram extraction vs 16.7 ms per tree-sitter parse). Always require `--glob` with `--ast`.

## Analysis

- **Query hot path** (trigram extraction only): <10 µs for 10 KB, scales linearly with source size.
- **Symbol hot path** (trigram + tree-sitter): trigram gets you to ~10–100 candidates in <1 ms, then tree-sitter adds ~16.7 ms/file overhead.
- **Cold indexing**: ~800 ms for 1 K files → ~50 K files/minute throughput. Parallel rayon indexing makes this viable.
- **Posting list** budget: 2.8 ms for a 10 K-file corpus with dense trigrams. For 100 K-file corpora this would be ~28 ms; use `max_posting_list_entries` to keep query latency under 10 ms.

## Benchmark Design Decisions

- **Bench 1 (extraction)**: Uses `make_rust_source(10_240)` which generates deterministic Rust with realistic identifier density. The "no locations" variant mirrors the query path; "with locations" mirrors the index path.
- **Bench 2 (intersection)**: Synthetic posting lists chosen to produce ~50% overlap, stress-testing the intersection algorithm without needing real files.
- **Bench 3 (roundtrip)**: `sample_size(10)` due to disk I/O; uses `TempDir` with per-iteration cache deletion to guarantee cold starts.
- **Bench 4 (tree-sitter)**: 100 files × ~200 lines each. Realistic: trigram filter would return ~10–100 candidates on a large codebase. Rust grammar chosen as the most mature and commonly benchmarked.

## Latency harness baseline (2026-09-22, HEAD before WP1–WP4)

Measured with `tests/latency_budget.rs` on HEAD `b4b7def` (v1.7.2):

```text
cargo test --release --test latency_budget -- --ignored --nocapture --test-threads=1
```

**Setup**: deterministic synthetic corpus (`test_helpers::synthetic_corpus`, seed 7):
2000 `.rs` files, 34 MB source, 154 MB `.reflex/` index. Machine: AMD Ryzen 7 7840HS,
16 logical cores, Linux. Page cache warm (corpus generated and indexed in an earlier
run; ~15 s for generate + index). N = 11 runs per shape; `first` is the first of the
11, `median`/`p90` over all 11 (nearest-rank p90). All times in ms.

The in-process harness builds a fresh `CacheManager` + `QueryEngine` per call, exactly
as the MCP `search_code` handler does, so the MCP − in-process delta is the stdio
round-trip (JSON-RPC framing, result serialisation, freshness check) and nothing else.

### in_process

| shape | hits | first | median | p90 |
|---|---:|---:|---:|---:|
| zero_hit | 0 | 5.10 | 3.77 | 4.08 |
| rare_ident | 3 | 4.41 | 4.89 | 5.47 |
| common_ident_limit1 | 26969 | 3689.56 | 3689.56 | 4834.53 |
| common_word_limit1 | 52010 | 781.09 | 742.91 | 827.50 |
| common_word_count | 52010 | 901.49 | 796.68 | 942.38 |
| regex_getset | 4000 | 457.89 | 483.88 | 528.47 |

### mcp (real `rfx mcp` child over stdio)

| shape | hits | first | median | p90 |
|---|---:|---:|---:|---:|
| zero_hit | 0 | 10.74 | 10.10 | 11.46 |
| rare_ident | 3 | 7.30 | 6.59 | 7.28 |
| common_ident_limit1 | 26969 | 3902.71 | 3599.60 | 3866.76 |
| common_word_limit1 | 52010 | 669.01 | 672.41 | 732.51 |
| common_word_count | 52010 | 2682.15 | 730.03 | 2326.41 |
| regex_getset | 4000 | 447.65 | 438.57 | 464.05 |

`initialize_ms`: 3.48 · `first_call_ms` (zero_hit, includes cold open): 14.08

Parity: every shape's hit count matched a `\b…\b` line scan of the generated files in
both harnesses (the harness asserts this unconditionally).

### Budgets that would fail today (`REFLEX_LATENCY_BUDGET=1`)

Budgets were **not** tuned; they encode the target, not the baseline. Medians vs budget:

| shape | in-process budget | in-process median | MCP budget | MCP median |
|---|---:|---:|---:|---:|
| zero_hit | 5 | 3.77 ✓ | 20 | 10.10 ✓ |
| rare_ident | 20 | 4.89 ✓ | 35 | 6.59 ✓ |
| common_ident_limit1 | 50 | **3689.56 ✗** | 65 | **3599.60 ✗** |
| common_word_limit1 | 50 | **742.91 ✗** | 65 | **672.41 ✗** |
| common_word_count | 150 | **796.68 ✗** | 165 | **730.03 ✗** |
| regex_getset | 300 | **483.88 ✗** | 315 | **438.57 ✗** |

So the CI budget step is expected to fail until WP1–WP4 land; that is the point.

### Observations

- **`limit: 1` buys nothing.** `common_ident_limit1` (3.7 s) and `common_word_limit1`
  (0.74 s) cost the same as fetching everything: `search_with_metadata` materialises
  and sorts the full result set, then `truncate(limit)` (`src/query/mod.rs`, "Step 6").
  `pagination.total` is computed from the full set, so an early-exit would have to
  give that up or count separately.
- **`ident_7` is 5× slower than `config` despite half the hits.** Every one of the
  20 000 `ident_N` identifiers shares the trigrams `ide`/`den`/`ent`/`nt_`, so the
  posting lists are near-universal and the candidate set is essentially the whole
  corpus; the cost is line-by-line `\b` verification, not the trigram intersection.
  Real codebases have the same shape (`get_`, `set_`, `_id`, `handle`…).
- **The stdio transport is cheap.** MCP − in-process is ≈ 2–6 ms on the small shapes
  and within noise on the large ones; the MCP path is even slightly faster on
  `common_word_limit1` (columnar serialisation of 1 row vs the in-process test's own
  overhead). Cold open of the child is ~14 ms including `initialize`. The process
  boundary is not where the field-test latency comes from.
- **`common_word_count` over MCP has a bimodal tail**: 2 of 11 runs at 2.3–2.7 s
  against a 730 ms median (p90 2326). Not seen in-process in this run; worth
  re-checking after WP1 rather than chasing now.
- **Index is 4.5× the source** (154 MB for 34 MB). `content.bin` is a full copy;
  the rest is `trigrams.bin`. Synthetic identifiers are near-random so this is a
  pessimistic ratio, but it is the one the field test on a 30 MiB tree will see.
- **Both `#[ignore]` tests must run with `--test-threads=1`.** In the first (parallel)
  run the in-process medians were 5–15 % higher because the MCP child competed for
  the same cores. The CI step pins `--test-threads=1`.

## Latency harness after WP1–WP3 (2026-09-22, same box, warm cache, `--test-threads=1`)

Commits: WP0 harness `2a20431`, WP2 open-index handle `b18ae06`, WP1 intersection
`da731e0`, WP3 early termination + parallel line-restricted regex (this commit).
`hits` with a `+` is a lower bound: the search stopped once the page was full.

### in_process

| shape | hits | first | median | p90 | baseline median |
|---|---:|---:|---:|---:|---:|
| zero_hit | 0 | 1.73 | 0.03 | 0.05 | 3.77 |
| rare_ident | 3 | 0.18 | 0.15 | 0.18 | 4.89 |
| common_ident_limit1 | 216+ | 50.43 | 48.23 | 50.43 | 3689.56 |
| common_word_limit1 | 461+ | 2.95 | 2.67 | 2.98 | 742.91 |
| common_word_count | 52010 | 24.96 | 24.51 | 25.03 | 796.68 |
| regex_getset | 4000 | 9.15 | 9.84 | 10.60 | 483.88 |

### mcp (real `rfx mcp` child over stdio) — initialize 2.99 ms, first call 1.62 ms

| shape | hits | first | median | p90 | baseline median |
|---|---:|---:|---:|---:|---:|
| zero_hit | 0 | 0.09 | 0.07 | 0.09 | 10.10 |
| rare_ident | 3 | 0.25 | 0.16 | 0.18 | 6.59 |
| common_ident_limit1 | 216+ | 48.91 | 47.57 | 49.41 | 3599.60 |
| common_word_limit1 | 461+ | 2.82 | 2.82 | 2.94 | 672.41 |
| common_word_count | 52010 | 35.88 | 25.99 | 29.97 | 730.03 |
| regex_getset | 4000 | 11.92 | 10.78 | 11.92 | 438.57 |

Where the remaining time goes (`rfx query ident_7 --limit 1 --timing`):
`open 1.3 ms | candidates 45.2 ms | verify 1.1 ms | status 0.6 ms`. The intersection
streams four ~700k-posting lists (`ide`, `den`, `ent`, `nt_`) that do not narrow the
candidate set beyond what `t_7` already gave (105k candidate lines). Next step: stop
intersecting when the candidate set is small relative to the next list, and let the
(exact) line verification absorb the difference — planned on top of the V4 format.

## Latency harness after WP1–WP4 + intersection stop rule (2026-09-22, final)

V4 index on disk (`trigrams.bin` 30.3 MB for a 32.4 MB corpus, ratio 0.9x; 127 MB before).
`hits` with `+` = lower bound (page filled, verification stopped).

| shape | in-process median | MCP stdio median | baseline in-process | baseline MCP |
|---|---:|---:|---:|---:|
| zero_hit | 0.03 | 0.09 | 3.77 | 10.10 |
| rare_ident | 0.16 | 0.23 | 4.89 | 6.59 |
| common_ident_limit1 | 2.53 | 2.60 | 3689.56 | 3599.60 |
| common_word_limit1 | 3.16 | 3.56 | 742.91 | 672.41 |
| common_word_count | 30.23 | 31.95 | 796.68 | 730.03 |
| regex_getset | 12.13 | 11.71 | 483.88 | 438.57 |

MCP first call (cold open of the V4 index): 2.29 ms. `rfx query ident_7 --limit 1 --timing`:
`open 1.6 | candidates 1.7 | verify 1.9 | status 0.5 ms` — the intersection now stops after
the smallest list (`Intersection stopped early: 105497 candidates, next list 614023 bytes`).
In count mode the remaining time is building 27k–52k result objects (`verify` ~14 ms,
`group` ~13–20 ms on one thread); a paths-only or columnar-direct path would cut that.

Caveats: the synthetic corpus has 2,611 distinct trigrams and is not a git repo (no
`git status` in `status`); on a real repo the memoised status check adds ~10 ms to the
first call in each `REFLEX_FRESHNESS_TTL_MS` window (the CLI pays it on every run).

## Indexing throughput round (2026-09-23)

Baseline and result on a scratch clone of Kubernetes (27,448 indexed files, 245 MB of
text, 582 binary skipped; 16 cores, NVMe; release build; `RUST_LOG=info rfx index --quiet`).

| phase | 2.0.0 (a32b456) | after |
| --- | ---: | ---: |
| discovery | 1 s | 0.82 s |
| batch loop (read/hash/imports in pool + trigram build + flushes) | 22 s | 4.18 s (pool 3.45 s, sharded build 0.64 s) |
| files + branch tx | 1 s | 0.88 s |
| dependencies + exports (97,151 rows) | 504 s | 1.12 s |
| trigram merge/write (289 MB, 328,521 trigrams) | 5 s | 0.21 s |
| total | 532 s | 7.65 s |
| user / sys CPU | 357 s / 88 s | 37 s / 2.9 s |
| peak RSS (zsh `%M`) | 1367 MB | 1045 MB |

Root cause of the 504 s: `DependencyIndex::get_file_id_by_path` opened a connection per
call and, on an exact-match miss, ran `SELECT id, path FROM files WHERE path LIKE '%' || ?`
— a full scan of 27k rows (~9 ms) for each of ~53k unresolved internal imports. On the
Linux kernel the scan is over ~80k rows per miss.

The serial trigram build ran at ~11 MB/s (`HashMap` entry per posting on the main
thread); the merge decoded and re-encoded every list and then `read_to_end` the data
section (the size of `trigrams.bin`) to insert the directory.

Verification: `cmp` of `trigrams.bin` and `content.bin` against the baseline files is
identical for the whole tree; dependency row counts per type are identical
(external 9,580 / internal 53,538 (85 resolved) / stdlib 34,033).

What is left (k8s): 3.4 s in the pool is dominated by tree-sitter parsing of every Go
file for imports; the files transaction's per-file `SELECT id` (0.9 s); the discovery
walk (0.8 s, serial `ignore::Walk`).

## Background symbol pass round (2026-09-23)

Same Kubernetes clone. `rfx index-symbols-internal` after `DELETE FROM symbols`:

| step | wall | user CPU | notes |
| --- | ---: | ---: | --- |
| 2.0.0 | 44.9 s | 131 s | 5 threads; 40.3 s "parse" incl. serial per-file cache check; 256 MB JSON |
| + cached queries + byte-offset previews | 20.1 s | 40 s | still 5 threads, serial check, per-batch writes |
| + streaming writer, 8 threads, zstd, skip text tiers | 6.4–8.3 s | 49–64 s | load-dependent (browser + editor at load ~6); parse 63 s, encode 1.7 s |
| + one combined query per language | **3.4 s** | **25 s** | parse 24 s, encode 1.5 s; blob 28.6 MB |

Bench (`examples/symbol_bench.rs`, deleted after use) over the first 4,000 Go files:
tree-sitter parse 3.25 s vs full parse+extract 10.66 s before the combined query
(extraction 70%), 5.18 s after (extraction 1.73 s, 33%). Per-file: 6 query passes over
the whole tree cost more than parsing it.

Query path effect (latency harness, budgets on): `symbol_lookup` 7.1 → 2.9 ms median,
`find_references` 14.2 → 6.2 ms — cache misses parse with the same combined query.

## Incremental index round (2026-09-29, branch `feature/incremental-index`)

Kubernetes scratch clone (`git clone --no-hardlinks`, 27,448 files, 245 MB), 16 cores.
The machine was never idle (desktop apps keep the 1-minute load at 4–8); every number
has its load average. Base = 2.0.3 (`fff4f5a`, `/scratch/cache/rfx-pre-incremental`),
new = `f30bce6`; runs alternate (`benches/incremental/perf.sh`, 2 rounds × 3 runs each,
22:27–22:33 UTC).

### `rfx index` (A/B, load 5.5–10.8)

| scenario | 2.0.3 | `f30bce6` | gate |
| --- | --- | --- | --- |
| cold (6 runs) | 6.76–8.66 s, median 8.46 s | 7.35–7.80 s, median 7.47 s | ≤ +5 %: yes (−12 %) |
| cold peak RSS | median ~1,089 MB | median ~1,059 MB | not higher: yes |
| nothing changed | 0.83–0.96 s | 0.19–0.24 s | see below |
| 1-file edit | 8.23–9.38 s, ~1.06 GB | 0.28–0.32 s, ~71 MB | < 1.5 s: yes |

The fastest single cold run is 2.0.3's (each round's first run after an idle pause);
by median and mean the new build is faster (one discovery walk feeds the config walk,
git state and the stored rows in parallel; `RETURNING id`; no per-import lookups).

**Nothing changed**, measured precisely (10 runs, load 3.5–4.6, `date +%s%N`): 186–192 ms
against a walk of 142–148 ms (the discovery walk alone) — **+30–34 %**; against the whole
discovery phase the log reports (walk ∥ git ∥ resolver configs, 148–154 ms), +21–30 %.
The gate (discovery + 20 %) is met only against the looser reading. What remains after
the walk: the meta.db commit (8 ms: the branch row and "Last updated" must be written,
and meta.db runs `synchronous=FULL`), classify (4.5 ms), process start and exit (~5 ms),
the post-walk binary check / manifest / config list (~7 ms), statistics and plan (~6 ms).
Removed on the way (each measured): the schema transaction in `init()` (30 → 4 ms), the
branch-hash load (14 ms) and full branch-row sync (12 ms) on the synced branch, two extra
commits, the statistics joins (22 → 3 ms), the stored-row load now parallel with the walk
(20 ms), the `df` check parallel, a 100 ms symbol-pass poll.

### Library path `Indexer::update_paths` (`examples/update_paths_timing.rs`)

| step | load | 1-file edit (warm) | add / delete |
| --- | --- | --- | --- |
| full lists into the `rfx index` code | 10–20 | 260–500 ms | — |
| change set (`publish_delta`) | 23 | 132–145 ms | 186 / 171 ms |
| rows by index lookups, `walk_seq` probes | 9 | 73–103 ms | 170 / 130 ms |
| resolver cache, `git status` overlapped, one dir fsync fewer (`f30bce6`) | 10 | **51–53 ms** | 90–95 ms |

The first update after an `rfx index` waits ~76 ms for the symbol pass that run spawned
(the yield); a watcher calling `update_paths` spawns none. What remains is durability:
the recent segment's fsyncs (~17 ms), the manifest (~6 ms), the meta.db commit (~7 ms).
"Searchable" adds the query (~70–80 ms, most of it the freshness check's `git status`).

### Merge (1,500 edited Go files, 16.9 MB > the 12.3 MB delta limit), load 8–9

3.42 s against a 7.38 s cold build: 25,948 files taken from the published stores,
1,500 read. Peak RSS 1,129 MB (+5 % over that run's cold build: the stores' pages are
mapped while the new base is built).

### Two tiers (`examples/delta_threshold_timing.rs`, 1,000-file delta live)

| | load | 1-file update |
| --- | --- | --- |
| one delta, rebuilt whole | 9–13 | 191–207 ms (write 128–134 ms) |
| recent + delta | 4–5 | 51–85 ms |

**Query cost of a live delta (skip-pointer decision).** Compared with the base before
the edit, some shapes looked 9–33 % slower — but a fresh base of the *same edited
tree* is just as slow: the edit changed them, not the delta. Delta vs a fresh base of
the same tree (15 runs each, load 4.3–5.1): all shapes −0.7 %, single shapes −9 % …
+6 %; the candidate phase, where the tombstone filter runs, +0.01 … +1.2 ms (within its
own run-to-run spread). No skip pointers.

### `latency_budget` (synthetic 2,000-file corpus; 12 alternating runs each, load 4–8)

All 24 runs green with `REFLEX_LATENCY_BUDGET=1`. Sum of the 18 shape medians:
63.18 → 61.31 ms (−2.9 %). Faster: `common_word_limit1` (−22 % / −24 %),
`mcp/common_word_count` (−13 %), `common_ident_limit1` (−5 % / −9 %). Above +5 %:
`in_process/rare_ident` 0.110 → 0.120 ms, `in_process/ci_regex` 0.195 → 0.215 ms,
`mcp/rare_ident` 0.165 → 0.185 ms, `mcp/regex_getset` 5.31 → 5.64 ms. Their per-run
ranges overlap (e.g. `ci_regex` 0.17–0.20 vs 0.18–0.24); `regex_getset` narrows through
the same literals on both binaries (45,679 → 2,000 candidate lines) and its CLI phase
timings overlap. Read as noise; not proven either way.

### Memory (peak RSS, `311b279` against 2.0.3, alternating runs, load 4–23)

| scenario | 2.0.3 | this branch |
| --- | --- | --- |
| cold `rfx index` (8 runs each) | median 1,059 MiB (1,023–1,075) | median 1,030 MiB (984–1,060) |
| `rfx index`, 1-file edit | ~1,034 MiB (a full rebuild) | ~69 MiB |
| `rfx index`, nothing changed | 37.3–37.8 MB | 34.5–34.8 MB |
| change past the merge limit (1,500 files, 3 runs) | 1,031–1,105 MiB (full rebuild) | 936–965 MiB (merge) |
| `rfx mcp` after 3 × `search_code` (absent / `Informer`) | 31.4 / 145.0 MB | 31.4 / 144.3 MB |
| `rfx query`, one shot (3 shapes) | 117–191 MB | +1.0 … +2.5 % (base only), +2.8 … +8.1 % with a 1,000-file delta live |
| process running `update_paths` (150 rounds) | — | levels off at 61–67 MiB |

Found and fixed on the way (both would have failed "peak RSS no higher"): the
no-change run opened the whole snapshot to check it (an 8 MB transient; now a
header check) and kept a full `Metadata` plus an absolute path per walked file
(now 24 bytes and the relative path); the merge left the old base's pages
resident (now `MADV_DONTNEED` after each batch). A one-shot query's +2 MB is fixed
cost: a larger binary (~1 MB resident) and the planning-size file's pages.

## Auto-update round (2026-09-30, branch `feature/auto-update`)

Every command updates a stale index before it answers. Numbers, A/B against `c2e0de2`
(the incremental index), Kubernetes scratch clone, 16 cores, load 16–24: see
`.context/AUTO_UPDATE_RESEARCH.md` ("As built"). Scripts:
`benches/incremental/auto_update.sh <rfx> <label>` and `mcp_edit_latency.py` (prints the
engine's `update_us` / `status_compute_us` per call).

- An edit-then-search costs the check (~60–90 ms, `git status`) + `update_paths` (50–70 ms,
  mostly the recent-tier publish and its fsyncs) + the search. A second check after the
  update cost ~100 ms more until `df8cb1e` settled the verdict from the updated paths.
- `latency_budget`: +1.6 % on the sum of medians, green 4/4 (fresh index: no update runs;
  the engine's handle moved from `OnceLock` to a `Mutex`).

## Parsed trees kept in `rfx mcp` (2026-12-12, 2.6.0 + `5e4296f`, branch `perf/mcp-tree-cache`)

`find_references` names each use's caller (`bind::enclosing_fns`): one tree-sitter parse
per file that holds a use. `bind::trees` keeps the parsed trees across calls in `rfx mcp`
(`bind::keep_parsed_files(true)` in `run_mcp_server`; off in the CLI and library),
for Rust (`parse_items`) and every `Table` language (Go, Python, Ruby, TS, JS, C, C++,
Zig). Java, Kotlin, C# and PHP already keep their own per-thread caches.

- **Key:** (parse kind, path, blake3 of the bytes read). The file is read and hashed on
  every call (16 KB: ~15 µs), so an edit, even one that keeps the size and mtime, is
  parsed again; the answer is the one a fresh parse gives. (path, size, mtime) was the
  first idea; the hash costs nothing next to the parse and has no same-mtime blind spot.
- **Bound:** 2 MiB of source text, least recently used out first (`BTreeMap` by tick).
  A tree is ~34× its text in RSS (300 synthetic Rust files, 4.6 MiB of text: +157 MiB),
  so ~70 MiB at the cap. (2026-12-13: 92 MiB estimated, each tree's index counted;
  see "Kept trees count the indexes they may get".)
- **Cost of one parse** (`enclosing_fns` on `src/mod_24/file_34.rs`, 16 KB, probe test,
  30 calls): 1.2 ms at load 6, 1.7–3.0 ms at load 10–16; a kept tree: 0.015–0.02 ms.

`latency_budget`, 12 alternating runs per binary (`5e4296f` vs the branch), medians of
the per-run medians, load 16–18 (other agents building on 12 cores):

| shape | in-process before | after | mcp before | after |
|---|---:|---:|---:|---:|
| zero_hit | 0.11 | 0.12 | 0.14 | 0.12 |
| rare_ident | 0.18 | 0.16 | 0.17 | 0.19 |
| common_ident_limit1 | 2.00 | 2.10 | 2.02 | 2.02 |
| common_word_limit1 | 2.91 | 2.71 | 2.82 | 2.89 |
| common_word_count | 21.79 | 20.85 | 6.82 | 6.71 |
| regex_getset | 8.60 | 8.15 | 6.99 | 6.97 |
| ci_regex | 0.24 | 0.26 | 0.33 | 0.31 |
| symbol_lookup | 4.05 | 4.08 | 4.38 | 4.24 |
| find_references | 9.89 | 9.61 | **10.15** | **8.28** |

The in-process harness calls the library (cache off): unchanged within noise. The MCP
shape's first call still parses (14.40 vs 14.22 ms). Budgets pass
(`REFLEX_LATENCY_BUDGET=1`). What is left of `mcp/find_references` over
`mcp/symbol_lookup` is the reference search and the JSON; the definition lookup itself
is the `symbol_lookup` shape (~4 ms).

## Climbs that do not walk from the root (2026-12-13, 2.7.0 + branch `perf/at-deep-input`)

**Cause.** tree-sitter 0.26's `Node::parent` (`ts_node_parent`) walks down from the root
to the node on every call, and `prev_sibling` / `next_sibling` / `prev_named_sibling`
start with that walk. A climb of `d` levels costs `d²`, and the binders (`--at`) and the
tests walk climb and step between siblings everywhere (544 calls in `src/`). PR #103 put
the caller lookup on one walk down (`bind::up::up`); `--at` was left.

**Mechanism** (`src/bind/up.rs`):
- `Parser::parse_indexed` (trait `ParseIndexed`) parses and registers the tree by its
  address (`TREES`, a `RwLock<HashMap>`; each thread keeps the last tree it stepped in,
  so a climb takes no lock). The tree is an `Indexed` (derefs to `Tree`); its `Drop`
  unregisters it before the tree is freed, and an entry is trusted only while
  `alive` (no two live trees share an address).
- `Climb` (`up`, `prev_sib`, `next_sib`, `prev_named_sib`) on a `Node`: the first steps
  of a tree walk down from the root as tree-sitter does (`parent_walk`, the same loop
  as `ts_node_parent`; siblings from the parent's children) and add what they cost
  (levels + half the children at each) to the tree's `work`. Past 4 × the tree's node
  count the index is built: one cursor walk, preorder `nodes` (32 B), `starts` (4 B),
  `[parent, prev, next]` (12 B) = 48 B a node. A node is found by a binary search on
  its start byte (preorder is document order), then its subtree id (an inline leaf's
  "pointer" is its data, so two equal tokens share it).
- tree-sitter quirks the index reproduces: `next_sibling` skips a zero-width node right
  after the node (Go's empty raw string content); in a tree with an error node its
  `next_sibling` misses tokens right after some nodes, so `next_sib` there is
  tree-sitter's call. Checked node by node (4 steps, index and walk) on 3.5 M nodes of
  the efficacy corpora (13 grammars, 2,120 files) and on `tests/corpus`
  (`bind::up::tests::steps_match`).
- **Enforced**: `clippy.toml` refuses `Node::parent`, the four sibling calls and
  `Parser::parse` crate-wide; the only `#[expect]` are in `bind/up.rs`. Every tree in
  `src/` (binders and symbol extraction) is parsed through `parse_indexed`.

**Deep input**, `rfx refs target --at F:L --json` (and `--tests`), one file per
directory, release, median of 3 (s); old at load 21 → 6, new at load 2 (other agents
building). Answers byte-identical at every depth.

| file | 1,000 at | 1,000 tests | 4,000 at | 4,000 tests | 20,000 at / tests (after) |
|---|---:|---:|---:|---:|---:|
| `a.rs` | 3.92 → 0.023 | 5.00 → 0.017 | 65.69 → 0.035 | 79.34 → 0.045 | 0.17 / 0.23 |
| `blocks.rs` | 2.91 → 0.015 | 3.19 → 0.014 | 23.94 → 0.027 | 30.50 → 0.031 | 0.10 / 0.13 |
| `a.go` | 0.23 → 0.016 | 0.20 → 0.010 | 0.70 → 0.021 | 1.34 → 0.019 | 0.08 / 0.08 |
| `a.ts` | 0.11 → 0.015 | 0.22 → 0.011 | 0.89 → 0.025 | 1.76 → 0.024 | 0.11 / 0.09 |
| `a.js` | 0.33 → 0.020 | 0.51 → 0.016 | 2.55 → 0.042 | 2.39 → 0.037 | 0.17 / 0.20 |
| `a.py` | 0.47 → 0.013 | 0.64 → 0.012 | 1.89 → 0.025 | 4.25 → 0.026 | 0.13 / 0.10 |
| `A.java` | 0.12 → 0.013 | 0.19 → 0.010 | 0.93 → 0.022 | 2.04 → 0.017 | 0.09 / 0.06 |
| `a.kt` | 0.64 → 0.015 | 0.75 → 0.012 | 3.15 → 0.025 | 3.65 → 0.025 | 0.10 / 0.09 |
| `A.cs` | 1.30 → 0.015 | 1.11 → 0.013 | 4.37 → 0.024 | 8.39 → 0.022 | 0.10 / 0.08 |
| `a.php` | 0.10 → 0.014 | 0.17 → 0.010 | 0.02 → 0.021 | 1.07 → 0.021 | 0.08 / 0.08 |
| `a.rb` | 0.70 → 0.021 | 0.32 → 0.014 | 3.58 → 0.032 | 2.92 → 0.034 | 0.16 / 0.14 |
| `a.c` | 0.13 → 0.013 | 0.15 → 0.009 | 2.22 → 0.020 | 1.33 → 0.015 | 0.08 / 0.06 |
| `a.cpp` | 0.89 → 0.018 | 2.06 → 0.013 | 12.20 → 0.030 | 16.33 → 0.028 | 0.12 / 0.12 |
| `a.zig` | 0.28 → 0.015 | 0.24 → 0.010 | 0.89 → 0.022 | 1.71 → 0.016 | 0.10 / 0.06 |


**Normal depth** (`benches/efficacy/corpus`, scratch copies): 20 definitions per language
(8 of the most-named, 12 by hash) in 11 languages, `--at` and `--at --tests`, 440
answers per binary, min of 2 runs, old then new, load 1.4–2.0. **440/440 answers
byte-identical** (one shape, ripgrep `is_empty --tests`, answers one of two
`possible` lists from run to run with the old binary as well: `.context/TODO.md`).
Sum of the 20 walks per language (s), old → new: Java 94.0 → 66.2 (−30 %), C# 10.4 →
7.8 (−25 %), Kotlin 16.6 → 13.7 (−18 %), C++ 7.4 → 6.1 (−17 %), Python 12.7 → 12.2,
Ruby 4.2 → 4.0, TypeScript 3.7 → 3.6, C 3.7 → 3.7, Go 9.4 → 9.4, Zig 4.6 → 4.6, Rust
144.5 → 145.2 (+0.5 %, within noise); `--at` alone level (Kotlin 5.4 → 4.5). All 440:
340.0 → 304.4 s. Peak RSS of the biggest walks: jsoup `Token.name` 130 → 157 MiB,
yamldotnet `Mark` 112 → 126, kotlinpoet `toString` 96 → 108, tokio `test` 105 → 117
(Java, Kotlin and C# keep parsed files per thread, now with their indexes).

**Budget** (`BUDGET_PER_NODE`). A fixed "index after 64 steps" built indexes for trees
the Rust binder parses and drops (`parse_items` / `open_expr_macros` reparse each file
up to 12 times): the Rust tests walk was +2–10 % slower (tokio `test` 24.6 → 25.1 s,
ripgrep `is_empty` 11.3 → 12.2 s). Work budget per node, release, alternating with the
old binary, 2 runs each, medians (s):

| walk (`--at … --tests`) | old | ¼/node | 1/node | 4/node | never |
|---|---:|---:|---:|---:|---:|
| tokio `test` | 24.72 | 25.08 | 24.72 | 24.69 | 24.80 |
| tokio `task` | 17.54 | 17.78 | 17.52 | 17.51 | 17.66 |
| ripgrep `is_empty` | 11.21 | 11.90 | 11.26 | 11.25 | 11.35 |
| ripgrep `line` | 8.77 | 9.35 | 9.13 | 8.78 | 8.81 |
| jsoup `Token.name` | 12.35 | 8.80 | 8.77 | 8.83 | 12.62 |

**Memory**: 48 B a node, 6–15 B per byte of source (jsoup `Element.java` 6.4, tokio
`harness.rs` 8.8, ripgrep `defs.rs` 12.1, fzf `terminal.go` 15.1), against ~34 B per byte
for the tree itself; only trees climbed past the budget have one. In `rfx mcp`, a kept
tree (`bind::trees`) keeps its index: the 2 MiB text cap (~70 MiB of trees) can hold up
to ~30 MiB of indexes more. (2026-12-13: the cache counts them now; see "Kept trees
count the indexes they may get".)

`latency_budget` (`REFLEX_LATENCY_BUDGET=1`, release, load 2.5) passes: `find_references`
median 7.69 ms in process, 6.20 ms over `rfx mcp` (9.61 / 8.28 ms on 2026-12-12 at load
16–18); the search shapes are untouched by this change.

## Binders read only their own language's files (2026-12-13, 2.8.0 + branch `perf/bind-own-language`)

**Binders and other languages.** `find_references` with `at` hands the binder every
code line that names the pattern, in every language (`mcp::bind_references`; the
tests walk's searches are already filtered to the target's language). Each binder
reads the files of those lines through its loader. Java, Kotlin, C#, PHP, Ruby and
TypeScript/JavaScript (`.ts .tsx .mts .cts .js .jsx .mjs .cjs`; no binder reads Vue or
Svelte) refused other files in the loader; Rust, Go, Python, Zig and C at each call
site. The C++ binder read them all with tree-sitter-cpp (`Cx::file`), whose error
recovery is quadratic on some text. Now every loader refuses other files; C++ reads C
and C++ by extension (`Language::from_extension`: `.h` headers, `.c` files; a `.pb.cc`
too, which `from_path` calls generated).

The deep files of `tests/deep_input.rs` in ONE directory, release, `rfx refs target
--at a.cpp:1 --json` (s): depth 2,000 1.1–1.3 → 0.02; 4,000 23.7 (1.4 without the
JavaScript file) → 0.03; 20,000 > 150 (killed) → 0.20. The other 12 files: 0.06–0.31 s
`--at` and `--tests` at 20,000, before and after (no other binder parsed a foreign
file). The old C++ answer there bound the `target()` calls of the Go, JS, Kotlin, PHP,
Python, Ruby, Rust, TS and Zig files as uses (12 lines); now only the C and C++ ones.

Corpora (scratch copies, indexed by the old binary, `--no-update`), definitions
sampled by a regex per language (8 most-named, the rest by hash, only those the old
binary answers), `--at` and `--at --tests`, old then new: C++ 40 (leveldb 20, nghttp2
20), C 20 (nghttp2), Python 20 (click, rich), Go 20 (fzf, gin), Zig 20 (zigimg): **238
of 240 answers byte-identical**. Both others are nghttp2 C++ `--at` with Go files among
the lines: `FieldStore::header` listed 30 lines of `integration-tests/*.go` as
`possible` (now `left_out`), `rand` gave one Go `left_out` row a caller (`in`) read by
the C++ grammar. Sum of times (s), old → new, load 4–9: C++ `--at` 5.69 → 5.45, `--tests`
16.73 → 16.70; C 2.26 → 2.26, 4.72 → 4.78.

Seen, not changed: the C++ binder binds a call in a `.c` file that defines its own
`int target()` to a C++ `target()` of the same arity (same before).

## Kept trees count the indexes they may get (2026-12-13, 2.8.0 + branch `perf/bind-own-language`)

`bind::trees` (`rfx mcp`) capped the source text of the files it keeps, 2 MiB, ~68 MiB
of trees. A kept tree whose climbs pass the budget gets an index (`bind::up`, PR #110)
the cap did not count.

**Memory per byte of text** (every file of one language per corpus, parsed and held in
one process, RSS growth; then every index built):

| corpus | files | text | tree B/byte | tree B/node | index B/byte |
|---|---:|---:|---:|---:|---:|
| tokio (Rust) | 712 | 4.8 MiB | 28.9 | 119 | 11.7 |
| hono (TS) | 401 | 2.3 MiB | 34.5 | 107 | 15.4 |
| jsoup (Java) | 216 | 2.5 MiB | 21.9 | 95 | 11.1 |
| rich (Python) | 213 | 1.7 MiB | 33.4 | 140 | 11.4 |
| fzf (Go) | 91 | 0.9 MiB | 32.1 | 99 | 15.6 |
| leveldb (C++) | 76 | 0.7 MiB | 32.2 | 108 | 14.3 |
| yamldotnet (C#) | 379 | 2.1 MiB | 25.7 | 154 | 8.0 |

The index is 48 B a node exactly (the RSS growth matched the bytes counted within 2 %).

**What the old cache held** (in process, release, `find_references` on the most frequent
identifiers, the text cap): tokio, 300 names × 3 rounds (7,000 lookups a round, the
working set larger than the cache): 10–12 of ~137 kept trees indexed, 3.7–4.0 MiB of
index beyond the cap; tokio, 40 names × 4 rounds (all kept, 1.8 MiB of text): 24 → 54 of
287 trees indexed, 4.4 → 7.2 MiB, growing each round; 10 tokio tests walks
(`at` + `tests`) × 2: 16 of 186, 5.0 MiB; hono (TS, the `Table` caller lookup): none.
Worst case: every kept tree indexed, 16 B a byte, ~32 MiB beside the trees.

**Counting an index once built** (tried first: a global count of built indexes, the
cache counting again when it moved, 68 MiB cap): the cache let trees go to make room
for indexes and parsed them again on the next round. tokio 300 × 3: hits per round
3,564–3,616 → 3,404–3,413; `rfx mcp`, tokio 40 names × 20 rounds: RSS at round 20
113 → 137–139 MiB, a round 0.57 → 0.66–0.71 s. Rejected.

**Chosen: count the index before it is built.** `cost` = 34 B a byte of text (the tree)
+ 48 B a node (`Indexed::index_bytes`, the index its climbs may build), fixed when the
file is kept; cap 92 MiB = 2 MiB of text at 34 + 12 B a byte (the median index density),
so a session keeps about the files it kept before, and the cap holds whatever gets
indexed. `up::tests::steps_match` checks that a built index takes what `index_bytes`
counts. `rfx mcp` on tokio, peak RSS and seconds per round, 2 runs per binary,
alternating, load 3–4:

| session | old RSS | new RSS | old s/round | new s/round |
|---|---:|---:|---:|---:|
| 40 names × 20 rounds (round 20) | 113.0, 112.7 | 112.8, 112.7 | 0.52, 0.52 | 0.55, 0.53 |
| 300 names × 3 rounds (round 3) | 174.4, 177.7 | 174.7, 177.3 | 4.25, 4.32 | 4.24, 4.21 |

## A tests walk that answered two ways (2026-12-13, 2.8.0 + branch `fix/walk-deterministic`)

**Symptom.** ripgrep, `rfx refs is_empty --at crates/printer/src/hyperlink.rs:79 --tests
--json`: two answers in 10 runs (6 / 4), the same on 2.7.0. Only `possible` differed:
`possible_count` 194 / 195, and in the second answer `crates/core/flags/parse.rs:96`
(`parse_low`) took row 29 and pushed `pathutil.rs:120` past the 40-row cap. `functions`
and `tests` were the same. Not a cap and not rayon: the walk fills its caps
(`walk_functions`, `WALK_SHADOW_FUNCTIONS`, `WALK_POSSIBLE_ROWS`, `WALK_FREE_HOPS`,
`HUB_USES`) in frontier order, which is the binder's line order (search rows by path,
line), and `bind::by_file_parallel` collects in input order.

**Cause** (`Cx::module_file`, `src/bind/rust.rs`). It took the crate root
(`File::base`) of the first file of the crate in `files`, a `HashMap`. ripgrep's
package `ripgrep` has two roots: `src/` (no `lib.rs` above `build.rs` and `tests/`) and
`crates/core/` (the `rg` binary, `[[bin]] path = "crates/core/main.rs"`). Instrumented
(6 runs): the 194-row answer came with `crate::flags::config` read under
`crates/core/` (4 runs), the 195-row one under `src/` (2 runs), where `config_args =
crate::flags::config::args()` has no type and `config_args.is_empty()` is a possible
use. The same walk read `flags/parse` and `flags/hiargs` under `src/` in some runs,
with no change to the answer.

**Fix.** Each crate's roots among the bound files are collected once per `bind`, in
path order; `module_file` returns the deepest module file under any of them. An audit
of `src/bind/` (every HashMap / HashSet iteration, rayon collect and per-thread cache)
found three more first-in-hash-order picks, now in path order: `field_type_as`'s
any-file fallback (Rust), the variant method `local_need` reads (`unset_tests`'
`files` is a `BTreeSet`), and the cut starts of `dispatch_left_out` (C#, PHP, Ruby;
`needs_reach` marks a node on a cycle as reaching nothing while it explores it, so
the start order reached the answer). Left open: `.context/TODO.md` "Stable output".

**After**, release, `--no-update`:
- `is_empty`: 10 of 10 runs one answer (the 194-row one, byte-identical to the old
  binary's majority answer).
- 52 ripgrep walks of the benchmark keys (every other key): old binary 3 runs each,
  all deterministic; new binary 2 runs each, all deterministic and byte-identical to the old answers
  (sweep times not compared: other runs shared the machine).
- Time, 5 walks, old and new alternating, median / min of 4 runs (s), load 3.4–9.6:

| walk (`--at … --tests`) | old | new |
|---|---:|---:|
| ripgrep `is_empty` | 14.92 / 12.31 | 15.12 / 11.43 |
| ripgrep `build_global` | 38.05 / 28.15 | 33.55 / 25.82 |
| ripgrep `write_colored_line` | 8.95 / 6.99 | 8.29 / 7.11 |
| tokio `bytes` | 18.04 / 13.50 | 18.49 / 13.67 |
| tokio `about_to_park` | 28.40 / 17.13 | 22.33 / 18.38 |

  Sum of minimums 78.1 → 76.4 s (an earlier 3-run round at load 4–5.6, before the
  roots were collected once per bind: 79.6 → 80.9 s): the same within the noise.
  The new answers are the old bytes on all five (`is_empty`: its 194-row answer).

**Tests.** `bind::rust::tests::a_crate_path_in_a_binary_target_reads_the_binary_root`
binds 32 times in one process (each `HashMap` gets new keys); on the old code it failed
in 9 of 9 runs, by the 1st to 3rd bind. `tests/stable_output.rs` has the same shape
(`src/fmt.rs` + a `cli/` binary root): the old code failed it in 2 of 3 runs.
