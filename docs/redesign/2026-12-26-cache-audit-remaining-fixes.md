# Cache audit remaining findings — closure (2026-12-26)

Follow-up to the static cache audit based on `85dfb8b1`, checked against `a328e291` and implemented on
`main`. The audit's outdated items (already fixed before this pass) remain as previously recorded:
fail-closed rank vote, async coalesced cache metrics/hotness flush, runtime model/tokenizer/binary
identity, streaming checksummed snapshots, atomic blob writes, resident expert bypass and monitor v78.

## Implemented in this pass

### P0 — lockstep correctness and core cache regression

- **P0-1 Deterministic lockstep boundaries.** `nextUncapturedPinnedPrefixMilestone` no longer queries
  node-local SSD/RAM snapshot contents; every rank derives the same pinned milestones. Block-checkpoint
  boundaries are computed deterministically (`nextBlockCheckpointBoundary(after:limit:)`, bounded by the
  self-contained cap) and used by both single-stream prefill and the continuous-four rank-0 scheduler.
  Scheduling depends only on shared config (`TTDD_CACHE_DISABLED`/block env), never per-node disk state.
- **P0-2 Contained restore failures and pre-validation.** Snapshot geometry/shape is fully validated
  before any live mutation (`validateSnapshotShape`: 32 GDP buffers exact element counts, 8 sparse
  counts/arrays, wide stream `3*3072`, MTP cursor/sparse/wide consistency). The parallel restore no
  longer shares a racy error flag. Any decode/shape/apply/MTP failure discards the poison key, resets
  target/slot/MTP atomically, records one miss and returns fail-closed 0. The continuous worker
  `.restorePrefix` handler catches cache errors and recovers instead of throwing out of the lockstep
  loop.
- **P0-3 Resolved engine fingerprint.** `TTDDCacheKey.fingerprint()` is now
  `ttdd-cache-v3|<model>|manifest=<…>|binary=<…>|tok=<…>|tpl=<…>|engine=<…>|rank=<…>|world=<…>`,
  composed exclusively from runtime-verified identity registered through
  `TTDDCacheKey.configureRuntimeIdentity(...)` (raw env strings are gone from the key;
  `TTDD_CACHE_*` variables remain test/CLI overrides only). Registration order:
  `NanoDistributedBackend.init` configures `modelManifestHash` (SHA-256 hex of the cluster+node
  manifest under the `TTDD.mistral5nano.node-manifest.v1` domain) and
  `engineProfileTag = NanoQualityLossProfile.canonicalCacheTag(...)` after resolving
  `NanoQualityLossProfile`, MTP enable and shard flags; `Mistral5NanoServeCommand`
  (`configureCacheIdentity`, also invoked by `Mistral5NanoRunCommand`) then sets the
  `TTDD_CACHE_RANK`/`TTDD_CACHE_WORLD_SIZE` envs and configures the binary tag
  (`sha256-<hex>` content SHA-256 of the executable, `size-mtime` fallback only if the read
  fails), tokenizer tag (`tekken-<vocabSize>-<specialCount>-<first 16 hex of the tokenizer file
  SHA-256>`) and template tag. `canonicalCacheTag` emits every resolved profile field in fixed
  order — `loss`, `q8`, `topk`, `pftopk`, `pfmaxu`, `pfchunk`, `mass`, `kv`, `dsa`, `mtprelax`,
  `mtpprob`, `mtpk`, `mtptopk`, `skip`, `shardd`, `shardu`, `mtp`, plus `idx=<bits>` only when
  indexer precision is not BF16 — with `mass`/`mtprelax`/`mtpprob` serialized as exact 8-hex-digit
  IEEE-754 Float bit patterns (canonicalized `-0.0`→`+0.0`, NaN→quiet NaN), so semantically
  identical settings share a fingerprint and any effective configuration change separates keys.
  The result is memoized only once identity is configured and no per-call env override is active.
- **P0-4 Bounded RAM metadata snapshots restored.** End-of-prompt, cancel/resume and new slot-release
  turn-end captures retain metadata-only GDP/wide/cursor snapshots in a bounded 8-entry RAM LRU while
  self-contained KV blobs remain SSD-only. Loaded SSD blobs are dropped from RAM after restore; RAM
  metadata snapshots are kept for O(1) slot rewind and repeated-prompt reuse. `resetSequence` and
  restore cleanup no longer discard the metadata cache.
- **P1-11 / P2-3.** `selectBestFreeSlot` computes `pinnedBaseline` from configured milestones instead
  of ephemeral RAM snapshots. Slot-0 MTP restore never bare-resets MTP while target stays at N; an
  inconsistent cursor without a self-contained MTP snapshot fails closed and resets target/slot/MTP.

### P1 — storage, quota, hot path

- **P1-1 checkpoint policy.** All block-checkpoint captures/boundaries are gated by cache availability
  and bounded by the self-contained cap; cursor aligns to block boundaries (including after a restore
  such as 8,576 -> 10,240). Cache-disabled runs no longer capture/drop checkpoints.
- **P1-2 codec hardening.** `TTDDPX03` format v3 uses explicit little-endian arrays and persists
  `createdAt`, SHA-256 payload digest, exact length and zero padding. Decode bounds `sparseCountRaw <= 64`
  and checks remaining bytes (`>= 20/block`) before reserving; GDP/sparse counts are bounded; engine
  validation checks full geometry/MTP shape before mutation.
- **P1-3 `expert_warm`.** Blocks restore in numeric order, pass up to 64 candidates per block with
  explicit global budget 32, enable L2 restaging, return actual staged/queued counts, record hit/miss
  from those outcomes, share snapshot TTL, omit redundant token IDs, recreate missing warm metadata when
  a snapshot exists, and delete warm rows when a snapshot is removed.
- **P1-4 trunk cache integrity.** Key includes source weight file size/mtime per path and
  `NanoInlineQ8Quantizer.layoutVersion`; cached slab files carry a 48-byte `TTDDTRK1` header with exact
  length and SHA-256 validated via `F_NOCACHE` reads before load; hit is recorded only after validated
  read, failure discards/rebuilds and records a miss; writes are `fsync`ed.
- **P1-5 store accounting/leaks.** `writeEntryLocked` returns `SQLITE_DONE` truth and replacements run
  in `BEGIN IMMEDIATE` transactions; failed writes roll back and remove new blobs; old blobs unlink only
  after commit; `registerFile` returns true only if the row survives quota and still references the
  file; temp/partial files cleaned; startup orphan sweep retained; quota purges expired first and counts
  `bytes + length(token_ids)`; metrics expose `actualBytes` (real blobs + SQLite/WAL/SHM); schema
  `user_version=2` rebuilds incompatible disposable tables; operational/lastError tracked; non-positive
  quota disables the store instead of clamping to 1 byte.
- **P1-6 phantom rows.** `contains`/`entryExists` verify file existence/non-zero size and prune stale
  rows; `longestPrefixMatch` prunes unreadable file candidates and continues; `fetchFile` too.
- **P1-7 exact-response billing.** Replay returns `cacheReadTokens: 0`, `cacheWriteTokens: 0` (and
  stores zeroed counters) so historical KV writes are never re-billed.
- **P1-8 async metrics/hotness.** Metrics JSON writes remain coalesced/bounded (0.5 s cadence, encoded
  outside lock on utility queue, explicit flush); hotness flush is scheduled off the inference thread
  and now encodes its copied counts on the background queue; WAL checkpoint remains passive.
- **P1-9 hotness.** v2 persisted decayed counts (30 min half-life), prefill unions weighted 0.25 vs
  decode 1.0, real L1 residency outcomes passed by expert residency, no synthetic restart ratios and
  no router-prior displacement (backend only uses `blockWeights()` for slot skew sizing).
- **P1-10 quota/pinning.** Quota eviction prioritizes transient metadata and protects pinned snapshots
  (kind 0) and quantized trunk slabs (kind 6); `contains` refreshes sliding recency/expiry.

### P2

- **P2-1 exact-response.** Key no longer includes `pc=`; concurrent identical misses coalesce via
  `MistralResponseCacheFlight`; caching remains diagnostic-greedy or explicit stochastic opt-in.
- **P2-2 prefix lookup.** `longestPrefixMatch` enumerates candidate lengths then point-probes by
  computed prefix hash, validating `token_ids`; expiry index added; NULL vs empty blob distinguished.
- **P2-4 TTL/timestamps/endianness.** `createdAt` serialized; snapshot TTL honored; touch extends expiry
  (sliding TTL); v3 codec writes/reads explicit little-endian arrays.
- **P2-5 accounting.** Tokenization/grammar/tool-catalog/response/warm/trunk hits counted only after
  successful decode/validation; corrupt entries discarded and counted miss; restore records one miss on
  failure and one hit on the matched kind; corrupt longest candidates are skipped and next-best tried.
- **P2-6 grammar.** Vocabulary hash is length-prefixed UTF-8; grammar key versions builder/wire format;
  non-canonical JSON fallback bypasses cache; compiled regexes cached in `NSCache`.
- **P2-7 tool catalog.** Serialization failure bypasses cache (no empty-Data key); JSON key versioned.
- **P2-8 store init.** PRAGMA/schema failures fail closed (`operational`), schema `user_version`
  migration, correct rank supplied from serve.
- **P2-9 monitor.** Cache page honors `enabled`/`operational`/`updatedAt` freshness (LIVE/DISABLED/STALE),
  reads `TTDD_CACHE_METRICS_PATH`/`TTDD_CACHE_DIR` (including remote telemetry agents), uses
  `actualBytes`, updates `--view cache` help/error, fits every row to terminal width. Monitor **v79**
  built via `tools/build_ttdd_monitor.sh` (SHA-256 `8312944c05c5ec7c0f488e3c70fea764f0d859bf93c59bcddbd726c95ccab252`).
- **P2-10 I/O.** Snapshot writer buffers into 1 MiB sequential writes and closes via `defer`; snapshot,
  file-cache and trunk reads use `F_NOCACHE` pread rather than mmap/UBC.
- **O1/O3/O4/O5** addressed through the metadata snapshot, warm-tie/accounting, decayed prior and
  existing RAM segment/wire caches; **O7** word-level `memcpy` mask transfer, regex cache, and the
  rank-0 grammar-mask broadcast are implemented (`Mistral5NanoRingCollectives.broadcastRaw` on the
  transport's unidirectional 2-hop `broadcastFast`).

## Remaining boundary (architectural scope, current post-`cac80f4f` state)

Two distinct storage tiers must not be conflated:

1. **Disk-backed sparse KV rows scale to 1M context.** `NanoSparseKVStore` stores owned DCP rows in
   `F_NOCACHE` per-block SSD files with a bounded power-of-two RAM hot ring, so working context
   scales to 1,048,576 tokens per session and 4×1M in shared-KV mode without heap growth.
2. **Persistent self-contained SQLite prefix snapshots are intentionally bounded.**
   `NanoPrefixCachePersistence` snapshots are self-contained (full GDP/wide/cursor state in one
   blob) and capped by `TTDD_NANO_MAX_SELF_CONTAINED_TOKENS` (default 16,384; opt-in clamp
   `64...131,072`). There is **no** disk-streamed delta/chained 128K–1M persistent prefix
   checkpoint format; a full-chain segment/delta KV format is not adopted (it would require a new
   on-disk KV composition format and physical 8 GB zero-swap revalidation). Bounded snapshots must
   never be represented as full 1M persistent prefix checkpointing.

- Grammar mask ring transfer uses `Mistral5NanoRingCollectives.broadcastRaw` (unidirectional 2-hop
  `broadcastFast` from rank 0, 32 KiB mask per constrained decode token), not `allGatherRaw`.
