# Nine SQLite Cache Layers + TTDD Monitor Cache Hit-Rate Page

**Date:** 2026-12-26
**Commits:** `91d92845` (9 caches + monitor page), `ba5716f2` (monitor v77 + response-cache toggle), `ddfb24e2` (checkpoint RAM/trunk I/O/seed fixes), `473efecd` (immediate cache-metrics flush)
**Candidate engine binary:** `mistral-run/ttdd-opt` on `node1`–`node4` SHA-256 `b32242514965bad0749f60e4bbab3e54c78c8c9ed7d29d1c16c9e1dd5dcb5e60` (production `ttdd` and emergency fallback `ttdd-test` untouched)
**Monitor:** `ttdd-monitor` **v77**, SHA-256 `9906b8a3e47c0757929381a119425f48b8fa9a11012b881f145e4fee047d702c`, deployed to `node1`–`node4` with agents restarted

## 1. Implemented Architecture

### Shared SQLite cache store (`Sources/Core/TTDDCacheStore.swift`)

- SQLite WAL (`synchronous=NORMAL`, `busy_timeout=5000`) at `~/Downloads/TTDD/run/ttdd-cache/cache.sqlite` (`TTDD_CACHE_DIR` override), large blobs in `blobs/`.
- **Combined 16 GiB per-node quota** across SQLite values + blob files with LRU eviction (`TTDD_CACHE_QUOTA_BYTES` override).
- Tables: `cache_entries` (kind, key, token_count, token_ids, value/file_path, bytes, created/last_used, expires_at), `cache_stats` (cumulative hits, misses, entries, bytes per kind), `cache_substats` (per-sub-kind hits/misses for `chatwire`/`tokseg`/`tok`/`toolrender`, schema `user_version=3`).
- Fingerprint `TTDDCacheKey.fingerprint()` (`ttdd-cache-v3`) is built from runtime-verified identity, not raw env strings: `model|manifest=<cluster+node manifest SHA-256>|binary=<sha256 content digest of the executable>|tok=tekken-<vocab>-<special>-<tokenizer SHA-256 prefix>|tpl=<template tag>|engine=<canonical NanoQualityLossProfile profile tag with exact Float bit patterns>|rank|world`, registered via `TTDDCacheKey.configureRuntimeIdentity(...)` by `NanoDistributedBackend.init` (manifest + engine tag) and `Mistral5NanoServeCommand.configureCacheIdentity` (rank/world/binary/tokenizer/template). `TTDD_CACHE_FINGERPRINT` remains a test/CLI override only.
- Atomic metrics JSON at `~/Downloads/TTDD/run/ttdd-cache.metrics.json`, written by a coalesced async writer (0.5 s cadence, encoded/written off the store lock on a utility queue). Hit/miss and sub-kind counters accumulate in memory (`pendingHits`/`pendingMisses`/`pendingSub`) and are persisted transactionally by `flushPendingStatsLocked` (`BEGIN IMMEDIATE` … `COMMIT`; counters zeroed **only after** a clean `COMMIT`, `NB-112`), flushed with each metrics publication; no SQLite `UPDATE` runs per lookup on the inference hot path.
- Disable switch: `TTDD_CACHE_DISABLED=1`.

### The nine implemented cache layers

| # | Kind ID | Implementation | License / key |
|---:|---|---|---|
| 1 | `prefix_snapshot` | `NanoPrefixCachePersistence` `TTDDPX03` streaming binary snapshot codec + SQLite/blob persistence of self-contained pinned snapshots (initially `2,048` / `8,576` tokens; milestone set now also includes the dynamic TTDD boundary and client breakpoints, all filtered to the self-contained cap `TTDD_NANO_MAX_SELF_CONTAINED_TOKENS`, default 16,384, opt-in up to 131,072), restored across restarts/slots | Token IDs SHA-256 + engine fingerprint; verified token IDs; loaded lazily in `restoreSlotPrefixIfAvailable` / `restoreLongestPrefixIfAvailable` |
| 2 | `prefix_trie` | Block-level checkpoints every `2,048` tokens (`TTDD_CACHE_BLOCK_TOKENS`), persisted SSD-only and **not retained in RAM** (avoided 8 GB node swapout), longest-prefix lookup | Same token-ID hash + kind; `defer` drops reloaded checkpoints after restore |
| 3 | `expert_warm` | On snapshot capture, persist L1-resident expert IDs grouped by MoE block (`residentKeys()`, max 64/block); on restore async `enqueueLookaheadPrefetch` up to 32 experts | Same prefix key; lookup records hit/miss |
| 4 | `expert_hotness` | `TTDDExpertHotness` records routed expert IDs in `prepareTopK` / `beginPrefillUnionLoad`; flushes top-64/block to SQLite; startup injects stored seeds ahead of router priors during `prewarmFromRouterPriors`; tracks seeded hits/misses | `hotness-v1|fingerprint`; `TTDDExpertHotness.shared.activateSeeds()` |
| 5 | `tokenization` | `tokenizePrompt` wrapper caches binary-plist token-ID arrays keyed by prompt + media expansions + fingerprint; records hit/miss | `tok-v1|fingerprint|media|prompt` |
| 6 | `grammar` | Persistent `Grammar.Compiled.jsonData` + prefill/stop IDs keyed by canonical `GenerationConstraint` + vocabulary hash; rebuilds `Grammar.Compiled` on hit | `xg-v2|fingerprint|vocabKey|format|constraint` |
| 7 | `quantized_weights` | `NanoTrunkSlab` caches full built trunk slab (`2,198 MiB` 0% / `1,788 MiB` 1%+) as node-local blob keyed by copy-op/bias/shard/MTP/q8/layout fingerprint; chunked 8 MiB read/write | `trunk-v1|...`; boot `9.62 s → 6.59 s` (0%), `9.83 s → 6.60 s` (1%) on cache hit |
| 8 | `exact_response` | `Mistral5NanoServeCommand` caches deterministic response tokens/stopped/usage when `temperature == 0` (or `TTDD_RESPONSE_CACHE_STOCHASTIC=1`), attachments empty, no constraint, no logprobs; greedy seed normalized to 0; disabled via `TTDD_RESPONSE_CACHE=0` | Canonical prompt IDs + max_tokens + sampling + prefix-cache flag |
| 9 | `tool_catalog` | `OpenAIToolCatalogBuilder.build` caches normalized `OpenAIToolCatalog` JSON keyed by canonical sorted tool JSON + `allowNamespaces` + fingerprint | `toolcat-v1|fingerprint|ns|base64(canonical tools)` |

The new file `Sources/Core/TTDDExpertHotness.swift` implements #4; `Sources/Mistral5Nano/NanoPrefixCachePersistence.swift` implements #1/#2/#3 codec and persistence.

> **Post-closure key/codec updates (2026-12-26 follow-up passes):** the table above shows the
> initial licenses; current key versions are `chatwire-v2` (typed binary encoding), `tok-v3`,
> `tokseg-v1`, `toolrender-v2`, `xg-v3`, `toolcat-v2`, `resp-v2`, `hotness-v2`, `trunk-v2`, all
> bound to the `ttdd-cache-v3` fingerprint. The snapshot codec is the `TTDDPX03` streaming binary
> format (format v3: explicit little-endian arrays, persisted `createdAt`, SHA-256 payload digest,
> 16 KiB alignment/padding), not binary plist. Full chat-wire prompts no longer persist `tok-v3`
> rows to SQLite (bounded process-local RAM LRU only); `recordSubKind` publishes `chatwire`/`tokseg`/
> `tok`/`toolrender` sub-kind counters into `cache_substats` and the metrics JSON `sub_caches`.

## 2. TTDD Monitor Cache Page (`v77`)

- New `MonitorView.cache` toggled by key **`c`** (`Sources/TTDDMonitor/Renderer.swift`, `main.swift`).
- New `Sources/TTDDMonitor/TTDDCacheMetrics.swift` reads `ttdd-cache.metrics.json`; `NodeTelemetry` now carries optional `cache` so remote telemetry agents (v77) relay each node's cache stats.
- Page shows all 9 layers as rows with per-node hit rate and hits/misses; `CACHE DISK x / 16 GiB`, entries, and `4/4 ONLINE`.
- Rank-0-only caches (#5, #6, #8, #9) populate only on node1 (HTTP request path); shared node-local caches (#1–#4, #7) populate on all nodes.
- **v78 update (2026-12-26):** cache page now renders per-node cache disk usage (`n1 2.4/16.0G  n2 …`) and per-node cache entry counts (`CACHE ENTRIES  n1 31  n2 24 …`) from every node's `TTDDCacheMetricsFile`, and works with the async coalesced cache-metrics writer added in the durability/latency fix. `ttdd-monitor` v78 SHA-256 `7c8c7fecfbe6c27389fb71f109b2fcd1d37fa18b93fce384247b056c9301da9e` built via `tools/build_ttdd_monitor.sh` and deployed to node1–node4; `--once --view cache` verified 9 rows × 4 nodes + per-node disk/entries.

Verified output from node1:

```
TTDD / CLUSTER MONITOR v77 · CACHE HIT RATES        ● LIVE    4/4 ONLINE
CACHE IDEA                      node1 % / hits/misses   node2 % / hits/misses   node3 % / hits/misses   node4 % / hits/misses
1 Persistent KV snapshot         91.7% 11/1              91.7% 11/1              91.7% 11/1              91.7% 11/1
2 Block prefix trie              50.0% 2/2               50.0% 2/2               50.0% 2/2               50.0% 2/2
3 Expert warm-preload            92.9% 13/1              92.9% 13/1              92.9% 13/1              92.9% 13/1
4 Expert hotness seed            14.9% 32269/184087      14.9% 32269/184087      14.9% 32269/184087      14.9% 32269/184087
5 Tokenization/template          12.5% 2/14             -- 0/0                  -- 0/0                  -- 0/0
6 XGrammar grammar               66.7% 2/1              -- 0/0                  -- 0/0                  -- 0/0
7 Quantized weights              50.0% 3/3               50.0% 3/3               50.0% 3/3               50.0% 3/3
8 Exact response                  7.7% 1/12             -- 0/0                  -- 0/0                  -- 0/0
9 Tool catalog                   66.7% 2/1              -- 0/0                  -- 0/0                  -- 0/0
CACHE DISK  4.18 / 16.00 GiB   ENTRIES 41
```

## 3. Qualification Results (node1–node4, 0% greedy, 8-bit KV)

### Stage A — fresh cache, 0% tier

- Cold 8,669-token prompt: `238.39 s`, `cached_tokens=0`, `cache_write_tokens=8668`.
- Warm 8,669-token prompt: `18.27 s`, **`cached_tokens=8576`**, `cache_write_tokens=92`.
- Block-level checkpoint prompt (`5,377` total, shared prefix >4,096): `41.63 s`, **`cached_tokens=4096`**, `cache_write_tokens=1280`.
- Tool catalog requests (same tool schema, two users): both `200`, cache hit on second (`tool_catalog` 2 hits).
- Grammar structured-output requests (same JSON schema, two users): both valid JSON, `grammar` hit on second.
- Identical short request twice: first `10.449 s`, second `7.055 s` (before greedy seed normalization fix; see Stage B).

### Stage B — restart persistence (new `ttdd-opt` binary, same cache dir)

- Restart 0% boot `9.62 s` (wrote `2,304,819,200 B` trunk cache entry), swapouts unchanged.
- Warm long prompt after restart: `18.14 s`, **`cached_tokens=8576`**, `cache_write_tokens=92` (persistent snapshot #1 + warm metadata #3).
- Block trie after restart: `41.84 s`, **`cached_tokens=4096`**, `cache_write_tokens=1281` (persistent checkpoint #2 loaded from SSD).
- Tool catalog/grammar after restart: hits persisted (`tool_catalog` 2/1, `grammar` 2/1).
- Identical short request after restart: first `10.086 s`, second **`0.113 s`** (`exact_response` hit; tokenization persisted).
- Expert hotness after restart: **`32,269` seeded hits / `184,087` misses** (cumulative; seed preload active).
- Quantized trunk cache: second 0% boot `6.59 s` vs `9.62 s`; first 1% boot wrote `1,920,614,400 B` entry (`9.83 s`), second 1% boot `6.60 s` (hit; final metrics `quantized_weights` hits `3`, misses `3`, entries `2`).
- **New swapouts across all Stage B boots/requests: 0 on all four nodes** (node1 `3219673`, node2 `1811456`, node3 `2047869`, node4 `1971357` unchanged). Earlier Stage A swapout increase with the checkpoint prototype was fixed in `ddfb24e2` by keeping block checkpoints SSD-only.
- Final smoke after immediate-metrics fix: boot `7.79 s`, warm long prompt `14.09 s` with `cached_tokens=8576`, cache disk `4.18 / 16.00 GiB`, monitor page 4/4 online; production `mistral-run/ttdd` 0% restored and healthy afterwards.

## 4. Tests & Verification

- `swift test --filter TTDDCacheStoreTests` on node1: **2/2 passed** (`put/lookup/metrics/longest-prefix/quota`, `expert hotness persistence/seeds`).
- `swift build` debug (all test targets) passed on node1; release build with receipt flags (`-O -target-cpu apple-m2 -warnings-as-errors`, C `-O2 -mcpu=apple-m2`) passed.
- SwiftLint strict: **0 violations** on all 16 changed files.
- `tools/build_ttdd_monitor.sh` verified `TTDD Monitor v77`; `--once --view cache` output verified 9 rows ×4 nodes.
- No production `ttdd` / `ttdd-test` binary or README modified; candidate remains `mistral-run/ttdd-opt`.

## 5. Known Notes / Follow-ups

- Block-level checkpoints are persisted at 2,048-token boundaries; arbitrary sub-boundary longest-prefix matching would require denser checkpoints (tradeoff: more SSD writes/eviction pressure).
- `exact_response` caches only deterministic greedy (or explicit stochastic opt-in) requests; real OpenCode `temperature=1.0` traffic intentionally does not hit it.
- Rank-0-only caches (#5/#6/#8/#9) show `-- 0/0` on nodes 2–4 in the cache page because only rank 0 executes the HTTP/prepare path; shared caches show on all four nodes.
- Re-run the 24-cell golden OpenCode baseline matrix against the new cache build to quantify multi-session gains (not yet done).


## Monitor v81 update (2026-12-27)

- Cache page now renders five additional per-node rows:
  - `KV STATS` (`<kvBits>b/<indexerBits>b <sessions>s <context>`, e.g. `8b/8b 4s 1M`)
  - `KV RAM` (per-store `residentMemoryBytes`: GPU replicated KV buffers + CPU hot rings **+ C3
    cold-row working-set cache**, `NB-129`)
  - `IDX RAM` (allocated DSA indexer key state)
  - `KV DISK` (on-disk `nano-kv-*.bin` bytes / configured 4-session max-context capacity in GiB)
  - `DISK FREE` (free/total data-volume GiB from `statfs`, or free GiB on narrow terminals)
- New backend stats (optional `kv` block in `ttdd-cache.metrics.json`, refreshed every 2 s while
  serving) carry `kv_bits`, `indexer_bits`, `sessions`, `context_limit`, `hot_bytes`,
  `indexer_bytes`, `disk_bytes`, `disk_files`, `max_context_bytes`, `shared_mode`, `updated_at`.
- Telemetry agents also scan `~/Downloads/TTDD/run/nano-kv-rank<N>/nano-kv-*.bin` as a fallback
  for `KV DISK` when an older production `ttdd` has no `kv` metrics block.
- `ttdd-monitor` **v81** SHA-256
  `c56a95ef8df55b99b8daf796c0fb9759adc3673a26713f54c364c14bdff4b344` built via
  `tools/build_ttdd_monitor.sh`, deployed to `bin/ttdd-monitor` on node1–node4 with agents
  restarted on nodes 2–4; verified live output:
  `KV STATS 8b/8b 4s 1M`, `KV RAM 102M`, `IDX RAM 4.1M`, `KV DISK 0.00/4.25G`,
  `DISK FREE 112.0/228.3G · 133.3/228.3G · 130.8/228.3G · 137.4/228.3G`.
