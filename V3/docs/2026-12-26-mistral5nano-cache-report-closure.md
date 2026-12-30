# Mistral 5 Nano Cache Report Closure & Todo Audit

**Date:** 2026-12-26
**Scope:** Close the bugs, issues and improvements from the Mistral 5 Nano cache report plus
the previously identified SQLite/file cache durability and cross-rank correctness fixes.

## Todo list

| Item | Type | Status | Evidence / implementation |
|---|---|---|---|
| A. Pre-mixer shortcut latent MoE router/expert prefetch | Improvement | **Already implemented; audited** | `NanoDistributedBackend` `encodeOpeningTransition`/`prepCB` computes router from `shortcutNormedBuf` before `attnCB`, signals `routerReadySignal`, runs `prepareTopK` NVMe DMA during attention; `SpecRouter`/`AMXSpecRouter` lookahead + `LookaheadStager` prefetch L+1/L+2. |
| B1. Resident pinned expert mode for high-RAM nodes | Improvement | **Implemented with direct bypass** | `NanoExpertResidency.residentPinned` + auto/forced sizing in `NanoDistributedBackend`: `TTDD_NANO_RESIDENT_EXPERTS=auto|1|0` (auto checks physical/available memory + Metal maxBufferLength against local routed+MTP shard + prefetch slots + reserve). Resident mode sizes the L1 slab for all local routed experts (and all MTP experts when MTP enabled), disables L2, prewarms all experts once into deterministic fixed physical slots, and serves routed decode/prefill/verify descriptors directly from the fixed slot map (`residentRoutedOffsets`), bypassing LRU/Clock-LFU lookup, eviction, hash locks and NVMe path on the hot path; MTP keeps its isolated full-capacity cache without evictions. 8 GB nodes stay in the tuned two-level mode. |
| B2. Skew-aware per-layer expert slot weighting | Improvement | **Implemented with miss-latency feedback** | TTDD's L1 cache is a shared global pool (not a flat per-layer cap), so runtime skew is already absorbed by LRU/Clock-LFU. `TTDDExpertHotness.blockWeights()` biases startup prewarm extra-slot allocation toward hotter MoE layers; `NanoExpertResidency` now records per-block demand-NVMe misses + wait latency in `waitReady`, and `adaptivePrefetchBudget(forBlock:base:)` scales L+1/L+2 speculative prefetch budgets by observed per-block miss latency (clamped 0.5×–2×), used by both temporal prefetch and SpecRouter/AMX lookahead. |
| C1. Tiered 1M-context prefix/DSA checkpoints | Improvement | **Implemented within memory-safe bounds + documented limit** | Prefix snapshots store all 32 GDP conv/recurrent states + 8 sparse MQA KV (hot+cold) + 8 indexer-key slices + wide/MTP state. Self-contained snapshot cap default 16,384, configurable up to 131,072 via `TTDD_NANO_MAX_SELF_CONTAINED_TOKENS`; dense checkpoint stride via `TTDD_CACHE_DENSE_BLOCK_TOKENS` (`TTDD_CACHE_DENSE_LIMIT_TOKENS`, default 32,768); 16 KiB file padding, SHA-256 checksum, `fsync` on streaming snapshot files. Sparse KV cold rows are already SSD-backed with `F_NOCACHE`. |
| C2. Wired DSA indexer + on-demand cold KV pages | Improvement | **Already implemented; audited** | `Mistral5NanoIndexerKeyStorage` keeps indexer keys in demand-grown shared Metal buffers (trimmed on slot release); `NanoSparseKVStore` keeps a power-of-two hot ring (write-back eviction, zero synchronous `pwrite` while rows fit) plus a direct-mapped C3 cold-row host-heap working-set cache (default 1,024 rows/store, included in `residentMemoryBytes`, `NB-129`), and stores older owned KV rows in per-block SSD files read with `F_NOCACHE`. Sparse attention score buffer is fixed ~512 KiB (`V * 16 * 2048`), not `max_context_len`. |
| D. Ping-pong scratch cache for MTP | Improvement | **Already implemented via checkpointed verify buffers** | `NanoSessionState` has per-step GDP conv/recurrent checkpoints, sparse/indexer cursor checkpoints and wide-stream checkpoints; `commitVerifiedPrefix` restores exact accepted index in O(1), zero target replay; test `testRealPackageNanoMTPDraftEngineAndZeroReplayVerifyParity` covers partial rejection. |
| 1. Atomic prompt-cache replacement / Code-4 races | Bug | **Fixed** | `TTDDCacheStore.writeBlobFileAtomic` uses unique `O_EXCL` temp + `fsync` + POSIX `rename`; `NanoPrefixCachePersistence.store` writes unique temp + SHA-256 + 16 KiB padding + `fsync`; trunk cache writes unique temp + `fsync`; failed registrations remove temps; startup orphan sweep (60 s guard) + previous-file cleanup on replacement; async metrics write catches `replaceItemAt` failure and falls back atomically. |
| 2. Gated DeltaProduct gate/RMSNorm order and 3-step update | Bug check | **Verified not a bug** | `nano_gdp_gated_norm64` multiplies by SiLU gate then RMSNorms (Mistral order); `nano_gdp_rank3_delta_norm_sram12` / `nano_gdp_verify_checkpointed` perform 3 sequential updates with decay `g,1,1` and distinct beta/k/v. |
| 3. Sequential vs parallel shortcut latent MoE wiring | Bug check | **Verified correct** | Router/routed experts consume pre-mixer `shortcutNormedBuf`; shared expert consumes post-mixer path; merge occurs in MoE finish. |
| 4. 72 sublayers / 40 blocks indexing | Bug check | **Verified consistent** | Manifest pattern is 72 chars (`32 M`, `8 *`, `28 E`, `4 -` = 40 decoder blocks); `Mistral5NanoBlock` carries explicit block/mixer/ffn/sublayers; state maps use `block.block`/geometry order; snapshot arrays iterate `geometry.blocks` consistently; prefix keys are token-based. |
| 5. MTP rejection poisoning GDP state | Bug check | **Verified already fixed** | Checkpointed `verifyCausalTokens` + `commitVerifiedPrefix` restores GDP conv/recurrent, sparse/indexer cursors, wide streams and history; tested parity. |
| 6. min_p / reasoning_effort / vocab fingerprint / 1M scratch | Bug check | **Verified / hardened** | `min_p=0.005` enforced and carried in both request and continuous control headers + fast min-p sampler. `reasoning_effort` is emitted in `[MODEL_SETTINGS]` tokens and included in rendered prompt/chat-wire keys, so token-hash prefix caches cannot collide across efforts. Fingerprint now `ttdd-cache-v3` with rank/world/model manifest digest/binary content SHA-256 (`sha256-<hex>` executable digest, not size+mtime)/tokenizer vocab+special+content SHA-256/template tag/`engine=` canonical profile tag (loss/KV/MTP/indexer fields as exact resolved values, Floats as hex bit patterns); 1M scratch bloat avoided as noted in C2. |

## Additional previous-report fixes completed in the same working tree

- **Cross-rank fail-closed prefix restore agreement:** rank 0 proposes the restore length; all
  ranks verify exact availability and decode; `allGatherUInt32` / `allTrue` ensure every rank
  restores the same token count or every rank falls back to 0. Implemented for both
  continuous-four (`.restorePrefix` carries proposed length + `.capturePinnedSnapshot`
  cross-rank action) and single-stream unified path (`agreedRestoreTokenCount`).
- **SQLite decode-path latency:** `PRAGMA wal_autocheckpoint=0` + explicit passive `checkpoint()`
  (called from background hotness flush); metrics JSON writes are coalesced and executed on a
  utility queue outside the store lock; `TTDDExpertHotness` flushes asynchronously off the
  inference thread.
- **Exact-key cache lookup:** `longestPrefixMatch(minTokenCount:maxTokenCount:)` supports exact
  agreement verification; staged single-entry snapshot cache avoids triple decode during the
  agreement handshake.
- **Cache key hardening:** `TTDDCacheKey.fingerprint()` (`ttdd-cache-v3`) is composed solely from
  runtime-verified identity registered via `TTDDCacheKey.configureRuntimeIdentity(...)` —
  `NanoDistributedBackend.init` registers the model manifest digest and the canonical
  `NanoQualityLossProfile.canonicalCacheTag` engine tag (exact Float bit patterns), and
  `Mistral5NanoServeCommand.configureCacheIdentity` registers rank/world, the executable content
  SHA-256 binary tag, `tekken-<vocab>-<special>-<digest16>` tokenizer tag and the template tag;
  `Mistral5NanoPackageReader` exposes `manifestDigest`; `Mistral5NanoTokenizer` exposes
  `tokenizerDigest`. Raw env strings no longer feed the key.

## Verification / audit

- Node1 selected tests passed: `TTDDCacheStoreTests` (3/3), `NanoPrefixCachePersistenceTests`
  (1/1, including 16 KiB alignment, magic `TTDDPX03`, and corruption rejection),
  `Mistral5NanoTokenizerTests` (1/1 with real Tekken tokenizer, segment-encoder and
  `leadingSystemEnd` boundary check).
- Node1 release build with warnings-as-errors succeeded (`ttdd` SHA-256
  `895f32c0f768f854eb162af2ae48c3003a07dc62e76ee0d2f6c3a9a4c65a6216`).
- SwiftLint clean on all changed Swift files; `git diff --check` clean.
- Audit result: no remaining compile/test regressions; cluster left stopped, no deployment
  performed (production binaries untouched).

## Explicit remaining boundary (architectural scope)

Two distinct storage tiers — do not conflate them:

- **Working KV context scales to 1M (4×1M in shared-KV mode) via disk-backed rows.**
  `NanoSparseKVStore` keeps owned DCP rows in `F_NOCACHE` per-block SSD files behind a bounded
  power-of-two RAM hot ring, so context length grows on SSD without heap growth.
- **Persistent self-contained prefix snapshots are intentionally bounded, not 1M checkpointing.**
  `NanoPrefixCachePersistence` snapshots above 16,384 tokens remain opt-in via
  `TTDD_NANO_MAX_SELF_CONTAINED_TOKENS` (clamp `64...131,072`) because capturing a full
  self-contained 128K-token KV snapshot materializes its KV/indexer arrays in RAM. There is **no**
  disk-streamed delta/chained 128K–1M persistent prefix checkpoint format today; that would need a
  new disk-streamed cold-KV snapshot format and is not enabled by default on 8 GB nodes. Bounded
  snapshots must never be described as full 1M persistent prefix checkpointing.
