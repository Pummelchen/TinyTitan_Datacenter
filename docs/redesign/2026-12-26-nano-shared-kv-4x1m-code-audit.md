# Code Audit: Mistral 5 Nano 4×1M-Context Cluster-Shared KV (2026-12-26)

Audit scope: implementation of the plan at
`docs/redesign/2026-12-26-nano-shared-kv-4x1m-plan.md` (plan audit:
`2026-12-26-nano-shared-kv-4x1m-plan-audit.md`). Status: **static audit complete; node
compile/tests/memory qualification pending** (see §7).

## 1. What was implemented

- **DCP-shared KV ownership** — unchanged: each node owns 1/4 of every session's sparse KV rows
  (`position % 4 == rank`) in `NanoSparseKVStore` with the existing `F_NOCACHE` per-layer SSD
  files and 4,096-row/rank hot rings; `TB4Net` continues to carry only sparse stage/partial
  records. `NanoSharedKV` centralizes the capacity/layout math (`localRows`, `kvBytesPerNode`,
  `kvBytesCluster`, `indexerBytesPerNode`, 4 sessions × 1,048,576 tokens × 8 sparse blocks).
- **q8 DSA indexer-key storage** (`Mistral5NanoIndexerKeyStorage`):
  - `.q8` precision: 128 B signed INT8 keys + 4 B FP32 scale = **132 B/row** (`-48.4%` vs 256 B
    BF16); demand-grown keys/scales buffers; trim on slot release; `preallocateRows` verification
    hook.
  - Deterministic quantization: BF16-round first, `scale = maxAbs / 127` (or `1` for all-zero),
    `q = clamp(rint(v / scale), -127, 127)` with round-to-nearest-even on both CPU and GPU.
  - Exact q8 snapshots packed into the existing `[UInt16]` shape (`rowCount * 128` words per
    block; 64 key words + 2 scale words = 66 used per row), preserving `validateSnapshotShape` and
    `NanoPrefixCachePersistence` wire compatibility; BF16 snapshots remain byte-identical.
  - `clonePrefix`, `rewind`, `reset`, `resetAndTrim`, `clearAllRows` all support both precisions.
- **GPU kernels** (`NanoMetalPipelines`): `nano_indexer_scores_q8`,
  `nano_indexer_scores_batch_q8`, `nano_indexer_q8_pack_f32_rows`,
  `nano_indexer_q8_pack_bf16_indexed`, plus Swift helpers that select BF16/q8 paths from
  `keyStorage.precision`. Legacy `Mistral5NanoIndexer` gains `indexer_scores_q8`,
  `indexer_q8_pack_f32`, `scoresQ8`, `encodePackQ8`, `encodeCandidatesQ8`.
- **All write/read sites updated** (no `.bf16Buffer` left in `Sources`):
  - CPU append sites (`NanoDistributedBackend` ×4, `NanoMultiSessionEngine` ×4,
    `NanoMTPDraftEngine` ×4) use `appendOwnedRowBF16`.
  - GPU pack sites (`NanoDistributedBackend` decode + short-CB single-token, verify-batch indexed;
    `Mistral5NanoSparseMQADCP` batch-2/4/8 and stage) use q8 pack kernels or BF16 paths.
  - Score sites (`NanoDistributedBackend` ×4, `NanoMultiSessionEngine` ×5,
    `NanoMTPDraftEngine` ×2, `Mistral5NanoSparseMQADCP` stage) use precision-aware helpers.
- **Shared-KV memory profile** (`NanoDistributedBackend`): `TTDD_NANO_SHARED_KV=1` defaults to q8
  indexer keys (unless `TTDD_NANO_INDEXER_BITS` overrides), caps default L1 at 2,048 slots
  (`TTDD_NANO_SHARED_KV_L1_SLOTS` override), sets L2 = 0, disables automatic MTP (explicit
  `TTDD_NANO_MTP=1` still honored), and emits a `[nano-shared-kv]` startup line with KV/indexer
  bytes for 4×1M. `TTDD_NANO_INDEXER_PREALLOC=1` preallocates every store to its maximum rows for
  zero-swap qualification.
- **Cache identity**: `NanoQualityLossProfile.canonicalCacheTag` appends `idx=<bits>` only when
  indexer precision is not BF16 (default BF16 cache keys unchanged; q8 cannot mix with BF16
  snapshots).

## 2. Static correctness findings

1. **Default-path invariance:** BF16 precision remains the default when neither
   `TTDD_NANO_SHARED_KV` nor `TTDD_NANO_INDEXER_BITS` is set. BF16 score helpers emit the same
   PSO, buffers, offsets, threadgroup sizes, and dispatch grids as before; BF16 append uses
   reserve + memcpy of 256 B; `canonicalCacheTag` is unchanged for `indexerBits == 16`.
   `NanoSparseKVStore` and the DCP ownership path were not modified.
2. **q8 storage layout / alignment:** q8 key rows are 128 B and scales 4 B; all q8 kernel bindings
   use buffer offset 0 with row indices passed as constants, avoiding non-256-byte-aligned
   `setBuffer(offset:)` bindings. BF16 direct pack still uses the existing `slot * 256` offset.
3. **GPU/CPU parity:** both CPU (`quantizeBF16Row`/`quantizeFloatRow`) and GPU
   (`nano_indexer_q8_pack_f32_rows`, `nano_indexer_q8_pack_bf16_indexed`,
   `indexer_q8_pack_f32`) round to BF16 first, use the same `maxAbs/127` scale, and use
   round-to-nearest-even (`rint` / `.rounded(.toNearestOrEven)`). Added unit test compares CPU vs GPU
   packed snapshot bytes bit-for-bit.
4. **Snapshot exactness:** q8 `packQ8Rows`/`unpackQ8Rows` store raw INT8 bytes plus exact FP32
   scale bits, with no BF16-dequantization round trip; restore/clone tests verify
   `snapshotRows().data` equality. `restoreRows` copies bytes via `Data.copyBytes` to avoid
   unaligned pointer loads.
5. **Legacy/audit paths:** `Mistral5NanoSparseMQADCP.clearForAudit` now calls
   `clearAllRows()` (also fixes a latent host-buffer over-run in the old
   `memset(maximumRows * 256)` when capacity < maximumRows); batch-2/4/8 and stage paths branch on
   `precision`.
6. **Shared-KV profile math:** `NanoSharedKVTests` asserts `1,048,576` tokens, 8 sparse blocks,
   `18,253,611,008 B` cluster / `4,563,402,752 B` per node at q8 KV (4 sessions), q4
   `2,415,919,104 B/node`, BF16 indexer `2,147,483,648 B/node`, q8 indexer `1,107,296,256 B/node`.
   `NanoDistributedBackend` telemetry uses `NanoSharedKV.localRows` and the same constants.

## 3. Static review notes / residual risks

- **Metal shader compilation is not validated on the MacBook** (Metal Toolchain absent); node1
  `swift test` and `NanoMetalPipelines` initialization must compile all four new shaders. If
  `device const char*` conversion needs adjustment, use `signed char`/`int8_t` equivalents without
  changing buffer layout.
- **q8 top-K fidelity vs BF16** is not a runtime parity claim yet; only the unit score tolerance
  test is defined. Existing model gates run on BF16 default; q8 is opt-in for shared-KV mode. A
  q8 quality/parity check on nodes remains one of the release gates.
- **Shared-KV zero-swap budget** (`L1=2,048`, `L2=0`, MTP off) is a tuned hypothesis until the
  4-node preallocate qualification runs; if swap holds nonzero, lower the default L1 cap and record
  the measured setting.
- **SwiftLint strict** (`-warnings-as-errors` in release build): new code was written avoiding
  force unwraps/casts/tries; `swiftlint lint --strict` is part of `build_m2_release.py` and will
  verify.
- **Test environment**: existing BF16 tests that access `storage.bf16Buffer` rely on unset
  `TTDD_NANO_SHARED_KV`/`TTDD_NANO_INDEXER_BITS` (node test runs will use no shared-KV env); q8 is
  covered by the new explicit-precision test class.

## 4. Verification plan (pending)

1. Wait for 24-cell golden baseline runner PID 13811 to complete and restore production; do not
   disturb running cells.
2. On `node1` (dirty checkout or post-commit clean tree):
   - `swift test --filter Mistral5NanoIndexerKeyStorageQ8Tests`
   - `swift test --filter NanoSharedKVTests`
   - `swift test --filter Mistral5NanoIndexerKeyStorageTests`
   - `swift test --filter Mistral5NanoContextCapacityTests`
   - `swift test --filter Mistral5NanoDCPTests`
   - `swift test --filter NanoDistributedBackendTests` (selected snapshot/indexer tests and full
     suite as time permits).
3. Commit/push; rebuild release on `node1` via `python3 tools/build_m2_release.py` (clean main
   checkout, Swift 6.4.4, warnings-as-errors, lint); deploy the artifact as `mistral-run/ttdd-opt`
   on all four nodes with SHA-256 verification (production `mistral-run/ttdd`, `bin/ttdd`, and
   `ttdd-test` untouched).
4. Run `tools/verify_nano_lockstep.py all` (stopping production only for the candidate verification
   window and restoring the default 0% production cluster afterwards).
5. Boot candidate on port 8090 with
   `TTDD_NANO_SHARED_KV=1 TTDD_NANO_INDEXER_PREALLOC=1` and verify four-node `Swapouts`
   `before == boot == after` + `[nano-shared-kv]` telemetry; record measured L1 setting.
6. Record results in this document and update plan checklist.

## 5. Release chain (pending)
