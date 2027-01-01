# TTDD v1 cache audit for V3 and Tier-3 disk KV cache

Date: 2026-12-30

Sources inspected: `V3/V1/Sources/Core/TTDDCacheStore.swift`,
`V3/V1/Sources/Core/TTDDExpertHotness.swift`,
`V3/V1/Sources/Mistral5Nano/NanoPrefixCachePersistence.swift`,
`V3/V1/Sources/Mistral5Nano/NanoSparseKVStore.swift`,
`V3/V1/Sources/Mistral5Nano/NanoExpertResidency.swift`, and
`legacy/pre-redesign/sources/TinyTitan/Infrastructure/Streaming/*`.

## Which v1 caches are useful for V3

| # | v1 cache | What v1 does | V3 today | Recommendation |
|---:|---|---|---|---|
| 1 | `prefix_snapshot` | Self-contained `TTDDPX03` checksummed snapshot (GDP, wide residual, cursor/MTP, short-context sparse KV) stored as a SQLite-indexed blob; SSD-only, lockstep restore, TTL/pin | `V2RadixCoWStatePool` keeps up to 5 GDP checkpoints and shared Radix-CoW KV pages **in RAM**; `V2OpenAIServingAdapter` pins the system prefix before serving; lost on restart | **P0 add.** Serialize a bounded V3 snapshot (GDP slot + referenced KV pages + indexer rows + wide state + Eagle/MTP cursor) into `TTDDCacheStore` (already linked via `Core`). Use rank-0 lockstep decision, SHA-256 + atomic replace, disk-only payloads, and keep the 8 GB zero-swap footprint unchanged |
| 2 | `prefix_trie` | Block checkpoints at deterministic 2048-token boundaries, SSD-only, longest-prefix lookup; dropped from RAM after restore | No persistent block trie; only live in-memory checkpoints | **P1 add** on the same serializer as #1. Keep checkpoints SSD-only and bounded (V3 snapshot ≈ 4 MiB GDP + ~278 KiB per 64-token KV page; e.g. 2K tokens ≈ 15 MiB). Avoid retaining checkpoints in RAM |
| 3 | `expert_warm` | Stores resident expert IDs per MoE block as snapshot metadata; on restore queues up to 32 prefetches | No prefix-associated expert warm list | **P1 add with #1/#2.** Use as a *prefetch hint* into the existing Tier-2 POSIX cache (not a correctness dependency); all ranks have the same routed top-10 but may differ in local residency, so use a lockstep/rank-0 list or union |
| 4 | `expert_hotness` | `TTDDExpertHotness` (in `Core`) flat 64x512 decayed score table, 30-minute half-life, async SQLite flush every 60 s, seeds top-64/block | Exact T1 currently seeds 0 fixed experts/layer; no persisted hotness | **P1 add, A/B first.** Reuse `Core.TTDDExpertHotness`; record routed top-10 per MoE block and use persisted hotness to bias background T2 prefetch or a small capped T1 seed. Do **not** eagerly pin a large fixed T1 seed set: fixed exact seeds measured worse on S1; keep parity/zero-swap gates and allow opt-out |
| 5 | `tokenization` | Rank-0 RAM LRU ahead of SQLite; exact prompt/template/tool-segment token IDs keyed by runtime identity | `V2ServeCommand` has no persistent tokenization cache | **P2 port** (HTTP/TTFT only; does not change decode step). Keep full chat-wire prompts RAM-only, bind key to model/binary/tokenizer/V3 profile fingerprint |
| 6 | `grammar` | Compiled XGrammar grammar + stop IDs persisted by canonical constraint + vocabulary hash | Adapter accepts an external `DistributedTokenMaskSource`; no grammar cache | **P2 port** for constrained serving only (rank-0 compile/load cost). Not relevant to unconstrained S1/S4 |
| 7 | `quantized_weights` | Caches rebuilt 2.2 GiB trunk slab as a validated blob to cut boot 9.6 s → 6.6 s | V3 packs/loads `trunk_v2.bin` directly into the sealed arena; no re-quantization/rebuild step | **Low priority / do not port now.** It was a boot-time cache for v1's slab builder, not a decode cache; profile V3 startup first |
| 8 | `exact_response` | Deterministic greedy response tokens/stopped/usage; coalesces identical in-flight misses; billing cache-read/write zeroed on replay | No response cache | **Low/P2 port** only with strict gating (temperature 0 unless explicitly opted in, no attachments/constraints/logprobs, seed normalized) and correct billing; not an S1/S4 timing lever |
| 9 | `tool_catalog` | Normalized OpenAI tool catalog JSON by canonical sorted tools + fingerprint | No tool catalog cache | **Low/P2 port** for HTTP prompt build; no decode-path benefit |

### v1 disk/IO cache mechanisms also worth reusing

- **Already matched in V3:** `F_NOCACHE` + `F_RDAHEAD=0` NVMe reads, LBA-sorted batches, LBA-sorted lookahead prefetch, unwired POSIX Tier-2 expert victim cache (`V2S3FIFOExpertCache` 800 q8 slots = 637.5 MiB), and S3-FIFO/Clock-LFU admission. No need to port `POSIXExpertVictimCache` or `LookaheadStager` again.
- **Recommended next:** V1's parallel expert readers saturate at **4 threads** (measured 3.92 GiB/s vs 2.43 GiB/s at 1 thread). V3 `V2NVMeReader` currently has **2** persistent workers (plus a single-request fast path). S4-distinct multi-miss batches move ~125 MB/step at ~1.5 GiB/s, so a 4-worker/2-bounce-window A/B is a promising cold-miss improvement; keep zero-swap and LBA-sort semantics.
- **Not recommended without a new A/B:** v1's `MetalExpertReader` (`MTLIOFileHandle`) was explicitly experimental and production stayed on `F_NOCACHE` pread; `F_RDADVISE` is of little value on the `F_NOCACHE` path.

## Implemented: V3 Tier-3 SSD KV page cache

`V3/Sources/TTDDv3/V3RadixCoWStatePool.swift` now has a third KV tier after
Tier-1 `IOGPU` and Tier-2 POSIX RAM:

- `PhysicalKVLocation.tier3Disk(slot:isQ4:)` and a fixed-stride `F_NOCACHE`
  file `v3-kv-pages.bin` (`1,024` slots x `278,528 B` q8 pages = `285 MiB`
  sparse per rank), default directory
  `~/Downloads/TTDD/run/v3-kv-rank<N>/`.
  Disable with `TTDD_V3_KV_DISK=0`; override with `TTDD_V3_KV_DISK_DIR`.
- **Tier-1 (`IOGPU`, 308 pages = 19,712 tokens)** stays the exact GPU working
  set. **Tier-2 (`POSIX`, 359 q8 pages = 22,976 tokens; default profile adds
  one q4 page)** remains the zero-SSD hot/warm victim tier. **Tier-3** activates
  only after T1+T2 q8 pages are full: the oldest cold full Tier-2 page is
  written to the `F_NOCACHE` file and its RAM range is reused, preserving
  lossless q8 content (no q4 quality loss while disk slots remain). When a
  selected logical page is on Tier-3, `ensurePagesInTier1IOGPU` reads it back
  into a Tier-1 slot and frees the disk slot.
- Capacity with the wired 65,536-token indexer: all **1,024 logical pages =
  65,536 physical tokens** are now representable across many sessions (e.g.
  16 x 4,096 tokens or 4 x 16,384 tokens), up from 42,752 default / 63,168 q4
  RAM-only tokens. CoW page sharing, prefix checkpoints, refcounts, and
  `validateInvariants` include the disk tier; partial tail pages stay in RAM.
- Telemetry: `kvSSDSpills`, `kvSSDReads`, `tier3Loads`, `tier3DiskPages`,
  `diskEnabled`, `diskFilePath`, plus `validateInvariants` checks free/used
  disk-slot accounting.

### Limits / next steps

- `V2RadixCoWStatePool.maxContextTokens = 1,048,576` is the MTP position
  bound; sparse KV/indexer residency is still capped at **65,536 tokens total**
  (1,024 wired indexer blocks). Reaching 1M sparse KV requires a v1-style
  DCP-sharded KV/indexer layout (or disk-backed q8 indexer keys) in addition to
  this page spill; indexer keys are **not** spilled here because every decode
  step scores all historical tokens.
- Spill/promotion is synchronous in the pool lock for first correctness. Add
  async prefetch/parallel cold-page prread and consider reducing the 95.5 MiB
  POSIX T2 KV allocation once disk spill is measured on long sessions; keep T2
  default for zero-SSD short/medium context.
- All requests that exceed T1+T2 now read cold pages from SSD on demand; this
  is a RAM-capacity/zero-swap path, not a free speedup for ≤42.7K-token
  sessions.

## Verification

- `V2RadixCoWStatePoolTests`: 15 tests passed, 1 skipped hardware gate
  (`testPhysicalArenaTier3DiskKVSpillRoundTrip` run separately with
  `TTDD_V2_HARDWARE=1`, passed: 2 spills, 1 disk read/promotion, byte-pattern
  round trip through the real `V2MemoryArena`).
- New unit test `testTier3DiskKVSpillPromotionAndFull16SessionCapacity`:
  16 sessions x 4,096 tokens = 65,536 tokens -> 357 disk pages, zero q4
  compactions, promotion returns a Tier-1 page, all disk slots reclaimed on close.
- 80-token exact Tree-MTP greedy parity on node1-node4: PASS.
- S1/S4 fork probe unchanged within noise (S1 69.25 ms, S4 90.96 ms), swap
  usage delta 0 on all four nodes; disk file created on all nodes at
  `run/v3-kv-rankN/v3-kv-pages.bin`.

## Update 2026-12-30: expert hotness engine disk cache wired into V3

- `V2DistributedModelRunner` configures `TTDDCacheKey` identity for the exact V3 engine (`manifest.sourceManifestDigest`, `ttdd-v3-exact`, tokenizer/template V3 tags) and activates persisted expert hotness seeds from the shared SQLite cache (`kind=expert_hotness`) at startup.
- V3 `resolveExactSlots` records each MoE layer's unique routed expert set through the new lock-only `TTDDExpertHotness.recordFast` path; `deinit` flushes decayed counts to `~/Downloads/TTDD/run/ttdd-cache/cache.sqlite` (verified V3 row updated: 197,334 B, fresh `last_used`).
- `V2LookaheadStreamer` augments per-block lookahead predictions with up to `TTDD_V3_HOTNESS_EXTRA` (default 4) persisted hot experts not already predicted, so restart/returning workloads prefetch known hot experts into Tier-2. Disable with `TTDD_V3_EXPERT_HOTNESS=0`; set extra to 0 to keep persistence-only.
- Measured with hotness enabled: S1 65.86 ms (`15.18 tok/s`), S4 fork 88.57 ms (`45.16 tok/s`), S4-distinct 176.69 ms (`22.64 tok/s`); 80-token exact Tree-MTP parity PASS on all ranks. KV Tier-3 disk files under `run/v3-kv-rankN/v3-kv-pages.bin` remain active.

## Update 2026-12-31: feature-complete V3 cache baseline

All planned V3 cache layers are now coded and wired:

1. **Persistent prefix snapshot (`.prefixSnapshot`) / block prefix trie (`.prefixTrie`) / expert warm (`.expertWarm`)** — `V3/Sources/TTDDv3/V3PrefixDiskCache.swift` implements the checksummed `TTDV3PX1` SSD codec and `TTDDCacheStore` bridge; `V2RadixCoWStatePool` exports/restores aligned q8 KV pages + wired q8 indexer rows + full GDP slot across T1/T2/T3; `V2DistributedModelRunner` persists pinned system prefixes as `.prefixSnapshot`, aligned 2048-token blocks as `.prefixTrie`, and resident expert IDs as `.expertWarm`, restores longest persistent prefixes in `prefillSession` and the lockstep serving coordinator, and queues `.expertWarm` IDs to background Tier-2 prefetch (`V2LookaheadStreamer.prefetchKnownExperts`). Disabled with `TTDD_V3_PERSISTENT_PREFIX=0`.
2. **Tokenization / template cache (`.tokenization`)** — the shared `Mistral5NanoServeCommand.encodeChatPrompt` / `tokenizePromptDetailed` caches are active in `V2ServeCommand` once runtime identity is configured (`configureCacheIdentity` before runner creation; runner adds V3 engine tag without overwriting model/tokenizer identity).
3. **Grammar (`.grammar`) / tool catalog (`.toolCatalog`)** — shared `TokenConstraints.swift` and `OpenAIToolCatalog.swift` cache paths are active in the V3 serving path.
4. **Exact response cache (`.exactResponse`)** — `V2ServeCommand` now caches deterministic responses (strict eligibility: temp 0 or explicit stochastic opt-in, no attachments/constraint/logprobs, seed normalized) with single-flight coalescing, binary plist payloads, no historical cache token billing on replay, and `TTDD_RESPONSE_CACHE=0` disable.
5. **Quantized weights cache** — not applicable to V3's direct sealed-arena `trunk_v2.bin` loader (no slab rebuild path; documented in audit).
6. **KV Tier-3 disk cache and expert hotness** — already implemented (`9019e70d`, `0000e741`).

Verification: `V3PrefixDiskCacheTests` (codec checksum corruption rejection, pool export/restore + SQLite cache layers, physical-arena byte round-trip PASS on node1), 80-token exact Tree-MTP parity PASS on all four ranks after wiring.

## 2027-01-01 V3 package cache audit (post-split, verified against V3/Package.swift)

- **Present and wired in V3 package:** #1 `.prefixSnapshot`, #2 `.prefixTrie`, #3 `.expertWarm` (`V3PrefixDiskCache` + `V3DistributedModelRunner.prefillSession`), #4 `.expertHotness` (`V3/Sources/Core/TTDDExpertHotness.swift` activated/recorded/flushed by the V3 runner), #7 quantized-trunk cache is not applicable (V3 loads sealed `trunk_v2.bin` directly), and KV Tier-3 SSD page cache (`run/v3-kv-rankN/v3-kv-pages.bin`, lossless q8, bounded 1,024 pages = 65,536 tokens, `TTDD_V3_KV_DISK=0` disables).
- **Not in the V3 package:** the V3 package has no serving CLI (only `ttdd-pack-v3`), so V1/V2-tree `V2ServeCommand` paths for #5 tokenization/template, #6 XGrammar grammar, #8 exact-response, and #9 tool-catalog are **not compiled into or reachable from V3**. `V3OpenAIServingAdapter` provides lockstep serving primitives but no HTTP server/cache orchestration. These four remain open work items and are not needed for unconstrained decode step time.
- **Disk placement / performance priority:**
  1. `expert_hotness` SQLite state and `.expertWarm` metadata are small and on the hot prefetch path — keep in `run/ttdd-cache/cache.sqlite` (few hundred KiB, high impact on first-token/prefetch hit rate).
  2. `.prefixSnapshot` / `.prefixTrie` blobs are multi-MiB prefix restores — keep in `run/ttdd-cache/blobs` (SSD-only, never RAM-resident except during restore); highest TTFT benefit.
  3. Tier-3 KV (`run/v3-kv-rankN/v3-kv-pages.bin`) is a cold RAM-overflow fallback only; place on the fast internal NVMe volume and avoid sharing contention with `experts.bin` during decode (it is only touched when T1+T2 KV are full).
  4. Tokenization/grammar/tool/response caches (when V3 serving CLI is added) are rank-0 SSD/RAM small entries; exact-response avoids full prefill/decode on replay and is the highest serving-impact cache after prefix snapshots.
- **Monitor updates for V3:** `ttdd-monitor` now understands V3 sidecars (`engine` field), adds a `V3` view (`--view v3` / key `x`) with `V3-EXACT` node labels, labels the cache page auto-served model as `Mistral 5 Nano V3`, and scans `run/v3-kv-rankN/v3-kv-pages.bin` (allocated blocks via `st_blocks*512`) as the fallback KV-disk source when V3 KV stats are absent. `V3DistributedModelRunner.publishMetrics` now publishes `kv` metrics (`kvBits/indexerBits/sessions/contextLimit/hotBytes/indexerBytes/diskBytes/diskFiles/maxContextBytes`) into `ttdd-cache.metrics.json` for the CACHE page. ALL monitor pages (NOW, HISTORY, CACHE, V2, V3) receive V3 cache/KV telemetry through the existing cache/metrics records; the monitor target itself still resides in `V2/Sources/TTDDMonitor` (the V2 tree has no `Package.swift` after the 2026-12-31 split, so a monitor rebuild requires restoring/porting that package target).


## 2027-01-01 — V3 self-contained serving CLI + cache wiring (V3-CACHE-01 COMPLETED)

- **CLI now lives in the V3 package:** `V3/Sources/CLI` is a library target (`CLI`) and `V3/Sources/CLIExecutable` is the thin `ttdd-v3` executable (`TTDDv3CLI`). `V3/Package.swift` builds both `ttdd-pack-v3` and `ttdd-v3`; `ttdd-v3 serve --engine mistral-v3` (and `--engine v3` / `TTDD_ENGINE=v3`) is accepted as an alias of the V3 `mistral-v2` continuous-sixteen path.
- **All four serving caches are now compiled into and reachable from V3:** #5 tokenization/template (`.tokenization` via `Mistral5NanoServeCommand.encodeChatPrompt` / `tokenizePromptDetailed`), #6 XGrammar grammar (`.grammar` via `XGrammarConstraintEngine.prepare`), #8 exact response (`.exactResponse` via `V2ServeCaches` strict eligibility + `MistralResponseCacheFlight` single-flight), and #9 tool catalog (`.toolCatalog` via `OpenAIToolCatalogBuilder` and `renderToolInstructions`). All use `TTDDCacheStore.shared` keys/tags and publish hit/miss/sub-cache telemetry (`chatwire`, `tok`, `toolrender`, etc.).
- **Verification on node1 (release build):** `ttdd-v3` executable built and prints CLI usage; `V3ServingCacheWiringTests` passed **3/3** on node1:
  - `testTokenizationToolCatalogExactResponseAndGrammarCachesRecordTelemetry` — first-write miss + replay hit for tokenization/tool catalog, binary plist exact-response round-trip with hit/miss/entries, XGrammar prepare compile/hit, and on-disk snake_case metrics decode containing all four cache rows.
  - `testExactResponseFlightAndKeySeparation` — single-flight waiter returns false after owner finish; sampling penalty/logit-bias keys stay distinct.
  - `testV3ServeEngineAliasParsesAsV3ContinuousSixteen` — `mistral-v3` CLI/env alias maps to V3 continuous-sixteen and 65,536-token context.
- **Build note:** the V3 test bundle/release build on node1 requires global `-Xswiftc -enable-testing -Xswiftc -target-cpu -Xswiftc apple-m2 -Xcc -mcpu=apple-m2 -Xcxx -mcpu=apple-m2` (avoids SwiftShims/Testing PCM feature mismatch under explicit module builds and enables `@testable import CLI`).
