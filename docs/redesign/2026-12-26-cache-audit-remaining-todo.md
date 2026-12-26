# Cache audit remaining findings — implementation todo (2026-12-26)

Base audited: `85dfb8b1`; checked at `a328e291`. Items already fixed/outdated at `a328e291`
(fail-closed rank agreement, async metrics/hotness writer, v2 runtime fingerprint, durable atomic
blob writes, streaming checksummed snapshot codec, resident expert bypass, monitor v78) are
retained and extended where the audit found residual gaps.

## P0 — correctness / liveness / core cache regression

- [x] **P0-1** Single-stream chunk boundaries must not depend on node-local SSD `containsSnapshot`
      (make pinned milestone scheduling deterministic across ranks; no local SSD `contains` in
      collective chunk sizing).
- [x] **P0-2** Contain restore/apply errors inside lockstep: pre-validate snapshot shape and
      geometry before mutation, never throw out of worker loop on cache I/O, discard poison keys,
      reset target/slot/MTP atomically on failure, return agreed fail-closed 0.
- [x] **P0-3** Fingerprint resolved `NanoQualityLossProfile` (all fields + overrides, canonicalized),
      resolved MTP/shard flags, model manifest, tokenizer, template, binary, rank/world; configure
      from backend-resolved profile, not raw env.
- [x] **P0-4** Keep bounded RAM LRU of metadata-only snapshots (end-of-prompt, cancel/resume,
      turn-end release) while self-contained KV blobs stay SSD-only; preserve fast slot rewind.
- [x] **P1-11** Compute `pinnedBaseline` from configured milestones, not ephemeral RAM snapshot list;
      avoid wiping reusable slot history on restore miss.
- [x] **P2-3** Slot-0 MTP restore must never bare-reset MTP while target stays at N; reset target +
      slot + MTP together and return 0 when cursor is inconsistent.

## P1 — correctness, storage, quota, hot path

- [x] **P1-1** Explicit checkpoint capture policy: deterministic boundary stops aligned to block
      checkpoints, bounded self-contained cap, gate all capture/persistence on cache availability,
      no dropped wasted captures when cache disabled, retain metadata checkpoints in RAM.
- [x] **P1-2** Snapshot hardening: bounded `sparseCountRaw`/allocation before reserve, geometry/shape
      validation (GDP count, exact buffer element counts, sparse count arrays, wide stream length,
      MTP presence/cursor consistency, token IDs), no raw parallel error flag race, atomic apply.
- [x] **P1-3** `expert_warm`: numeric block order, full candidate lists with explicit budget,
      L2 restaging enabled, honest staged/loaded hit/miss accounting, snapshot-tied TTL/lifetime,
      delete orphan warm rows with snapshot, omit redundant token IDs.
- [x] **P1-4** Trunk cache: include source weight file size/mtime/package identity + quantizer layout
      version in key, validate header/length/SHA-256 on read, discard/rebuild on mismatch, count
      hits only after successful validated read.
- [x] **P1-5** Store: `writeEntry` returns success, transactional/consistent stats, unlink old blob
      only after successful replace, cleanup every failed/tmp path, verify registration survived
      quota before `registerFile` returns true, startup tmp/orphan sweep, quota accounts token_ids
      and purges expired first, truthful operational flag + schema version migration.
- [x] **P1-6** `contains` and prefix lookup verify blob existence; prune phantom rows and stale
      unreadable candidates instead of blocking re-capture or returning early.
- [x] **P1-7** Exact-response replay reports zero historical cache-write (and zero fake cache-read)
      so API usage/ledger does not double-bill old writes.
- [x] **P1-8** Metrics/hotness writes remain coalesced off request/decode threads; WAL checkpoint
      passive/background (verify and tighten cadence).
- [x] **P1-9** Hotness: decayed token-weighted frequencies, persisted counts, no synthetic restart
      ratios, no displacement of router prewarm priors, metric counts real L1 residency/outcomes.
- [x] **P1-10** Quota protects pinned snapshots/trunk from small metadata churn; `contains` refreshes
      recency; class-prioritized eviction.

## P2 — medium / lower

- [x] **P2-1** Exact-response cache: inspect requested greedy intent/document diagnostic-only policy,
      remove `pc=` key fragmentation, single-flight duplicate requests, do not cache invalid output.
- [x] **P2-2** `longestPrefixMatch` point-probe by candidate length/hash instead of scanning/reading
      all BLOBs; index expiry; background/cheap expiry purge; fix SQL NULL vs empty blob.
- [x] **P2-4** Persist `createdAt`; honor snapshot TTL; sliding expiry on hit; explicit little-endian
      for UInt16/Float arrays and format version.
- [x] **P2-5** Record hits only after successful decode/validation; one miss per logical lookup;
      record matched prefix kind; count trunk read failure as miss; continue past corrupt candidates.
- [x] **P2-6** Grammar key: length-prefixed vocabulary hash, grammar/XGrammar format version,
      fail-closed canonical JSON fallback, RAM compiled-regex cache for custom tool validation.
- [x] **P2-7** Tool catalog: bypass cache when canonical JSON serialization fails (no `Data()` key).
- [x] **P2-8** Store init truth: operational state/metrics, check PRAGMA/CREATE results, schema
      `user_version`, reject non-positive quota clamp, correct rank.
- [x] **P2-9** Monitor cache page: honor `enabled`/`operational`/`updatedAt` staleness (STALE/DISABLED),
      custom `TTDD_CACHE_METRICS_PATH`/`TTDD_CACHE_DIR` env, `--view cache` help/error, final width fit.
- [x] **P2-10** Snapshot I/O: buffered large sequential writes (no per-scalar syscall storm), close in
      `defer`, `F_NOCACHE` pread for snapshot/trunk/file cache reads (no mmap UBC pollution).

## Opportunities (only where directly overlapping fixes above)

- [x] **O1** metadata-only RAM turn-end/cancel/slot-release snapshots (via P0-4).
- [x] **O3** snapshot-tied topical warm manifest (via P1-3 numeric/accounting/lifetime fixes).
- [x] **O4** decayed adaptive prior replacing static prewarm displacement (via P1-9).
- [x] **O5** RAM tokenization segment/wire path already added; keep SSD segment cache off critical
      miss path with async/bounded behavior.
- [x] **O7** word-level memcpy of grammar masks + compiled regex cache (via P2-6); full rank-0
      broadcast replacing all-gather remains deferred until the ring exposes a tested broadcast primitive.

## Verification

- [x] Unit tests: store overwrite/leak/quota/phantom blob/schema/migration, codec truncation/corruption
      /oversized lengths, TTL/createdAt/endianness, fingerprint profile collisions, warm order/L2/
      accounting, exact-response usage, tool catalog/grammar key, monitor staleness.
- [x] Build + tests on node1 (never run binaries on the MacBook); audit diff; commit/push `main`;
      sync wiki; rebuild candidate (`ttdd-opt`) and `ttdd-monitor` via `tools/build_ttdd_monitor.sh`
      (version bump). Leave production `ttdd` and emergency `ttdd-test` untouched.

## Verification record (2026-12-26)

- Node1 release tests: `TTDDCacheStoreTests` 7/7, `NanoPrefixCachePersistenceTests` 3/3,
  `Mistral5NanoCacheMicroTests` 1/1, `Mistral5NanoExpertCacheTests` 1/1, `Mistral5NanoKVCacheTests`
  2/2, `Mistral5NanoLinearWeightCacheTests` 2/2 — all passed.
- SwiftLint strict: 0 violations in all 17 changed files.
- Release `ttdd` SHA-256 `afde0e91843e24949702e16986b010e089fd84dcdb747b30339ff0f1b2b49106`
  copied to `mistral-run/ttdd-opt` on node1–node4 (identical hash verified).
- `ttdd-monitor` v79 built with `tools/build_ttdd_monitor.sh` (version auto-incremented), SHA-256
  `8312944c05c5ec7c0f488e3c70fea764f0d859bf93c59bcddbd726c95ccab252`, deployed to
  `bin/ttdd-monitor` node1–node4, all report `TTDD Monitor v79`.
- Production `mistral-run/ttdd` and `ttdd-test` untouched; cluster remained stopped.
- Commits: main `2550a4a3`; wiki `9c8d064`.
