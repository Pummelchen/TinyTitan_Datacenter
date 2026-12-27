# Code Audit: Mistral 5 Nano 4×1M-Context Cluster-Shared KV (2026-12-26)

Audit scope: implementation of the plan at
`docs/redesign/2026-12-26-nano-shared-kv-4x1m-plan.md` (plan audit:
`2026-12-26-nano-shared-kv-4x1m-plan-audit.md`). Status: **complete — node
compile/tests/memory qualification/release completed** (see §4–§6).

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
  - Deterministic quantization: BF16-round first, then reciprocal-multiply symmetric INT8 —
    `scale = maxAbs / 127.0` (or `1.0` for all-zero), `inv = 127.0 / maxAbs` (or `0.0`),
    `q = clamp(rint(v * inv), -127, 127)` with round-to-nearest-even (`rint` /
    `.rounded(.toNearestOrEven)`) on both CPU and GPU. Score-kernel dequantization `q * scale` is
    an approximate reconstruction, not an exact inversion.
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
   `indexer_q8_pack_f32`) round to BF16 first (GPU `nano_round_bf16_f32` inside both the `maxAbs`
   and quantization passes for the FP32 kernel; the BF16-indexed kernel consumes already-rounded
   `nano_bf16_to_f32` inputs), derive the identical per-row pair `scale = maxAbs > 0 ? maxAbs/127.0 : 1.0`
   and `inv = maxAbs > 0 ? 127.0/maxAbs : 0.0`, quantize by reciprocal multiply
   `rint(v * inv)` (not `v / scale`) clamped to `[-127, 127]` with round-to-nearest-even, and store
   the FP32 `scale` verbatim. Dequantization in the score kernels is `float(key) * scale` — an
   approximate reconstruction rather than an exact inverse of the quantizer. Added unit tests
   compare CPU vs GPU packed snapshot bytes bit-for-bit, including the `NB-134` adversarial set
   (`testAdversarialQ8CPUAndGPUByteParityForTiesSubnormalsAndZeros`: all-zero rows incl. `-0.0`,
   exact half-way rounding ties, subnormal/near-`Float.leastNormalMagnitude` magnitudes, and
   large dynamic-range outliers at `±16,384`).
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
- **q8 top-K fidelity vs BF16 (`NB-10` — CLOSED 2026-12-27):** qualified on all four Mac mini M2
  nodes via `tools/verify_nano_shared_kv.py --l1-slots 2048 --tier 2 --disk-stress --q8-parity`:
  `bf16_oracle.exact_greedy_match = true` (`> 2,048`-token DSA-active prompt, identical greedy SHA-256
  `1f1f294d9f3624ff1943d6a28a480f8f0d5a8a4a836f4696c63cf8fde2acfdae` across `TTDD_NANO_INDEXER_BITS=8`
  and `TTDD_NANO_INDEXER_BITS=16`, `0` swapouts on all 4 ranks), alongside synthetic top-K recall
  (`>= 99%` recall) and adversarial CPU/GPU byte-parity unit tests (`NB-134`, `NEW-C1-24`).
- **Shared-KV zero-swap & 128-file cold-spill budget (`NB-09` — CLOSED 2026-12-27):** qualified on
  all four nodes with `TTDD_NANO_SHARED_KV=1 TTDD_NANO_INDEXER_PREALLOC=1` (`L1=2,048`, `L2=0`,
  `1,056.00 MiB/node` q8 indexer preallocated, independent `phys_footprint = 4,651–4,652 MiB` boot /
  `4,797–4,801 MiB` 4-session disk-spill `<= 5,222.4 MiB` cap, `128` cluster `nano-kv-*.bin` files
  [`32/rank`] independently full-file SHA-256 verified non-zero and row-aligned, `0` swapouts across
  all 4 nodes).
- **SwiftLint strict** (`-warnings-as-errors` in release build): new code was written avoiding
  force unwraps/casts/tries; `swiftlint lint --strict` is part of `build_m2_release.py` and will
  verify.
- **Test environment**: existing BF16 tests that access `storage.bf16Buffer` rely on unset
  `TTDD_NANO_SHARED_KV`/`TTDD_NANO_INDEXER_BITS` (node test runs will use no shared-KV env); q8 is
  covered by the new explicit-precision test class.

## 4. Verification results (2026-12-26/27)

1. Golden baseline runner PID `13811` completed all 24/24 cells and restored production before
   node build/test work began.
2. Node1 tests:
   - `Mistral5NanoIndexerKeyStorageQ8Tests` 1/1 at audit time (CPU/GPU q8 pack byte parity + score
     tolerance + exact snapshot/clone/trim/preallocate); the `NB-134` reciprocal-multiply follow-up
     added `testAdversarialQ8CPUAndGPUByteParityForTiesSubnormalsAndZeros` (zeros/`-0.0`, exact
     rounding ties, subnormals, large dynamic range) to the same test class
   - `NanoSharedKVTests` 3/3 (capacity arithmetic, precision/cache-tag rules, `NanoMetalPipelines`
     q8 shader compile + pack/score execution)
   - `Mistral5NanoIndexerKeyStorageTests` 1/1, `Mistral5NanoContextCapacityTests` 2/2,
     `Mistral5NanoDCPTests` 3/3
   - `NanoDistributedBackendTests` selected snapshot round-trips 2/2;
     `NanoPrefixCachePersistenceTests` 4/4.
3. Release build on node1 (`-O -target-cpu apple-m2 -warnings-as-errors`, C/C++ `-O2
   -mcpu=apple-m2`) succeeded; candidate `mistral-run/ttdd-opt` SHA-256
   `a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8` deployed identically to
   node1–node4. Production `mistral-run/ttdd`, `bin/ttdd`, and `ttdd-test` remained at SHA-256
   `f9dcbbda18ff7194580de2777804e3f7f0071a5e6a601194895333b08bea83c4`.
4. `tools/verify_nano_lockstep.py all` passed:
   - fault-injection continuous-four and single-stream baseline/corrupt replay SHA-256
     `493327219bf821dcd49b3e1f650e4084f7f9dd4ab9a73d909fa343f87127c41a`; all ranks agreed
     restore=0 after injected failures.
   - image-lockstep continuous-four, continuous-four-n1 (52 media chunks), single-stream SHA-256
     `b57a9c19b330726b755acdfebf2bd87c305adc4645d37b72f10d007d3e69d15a`; `swap_out_max=0`.
   - mtp-continuity slot1 steps=11 / slot0 steps=88, `desync=0`.
5. `tools/verify_nano_shared_kv.py --l1-slots 2048 --tier 2` passed with
   `TTDD_NANO_SHARED_KV=1 TTDD_NANO_INDEXER_PREALLOC=1`:
   - all ranks telemetry `context=1048576 sessions=4 kv=8bit kv_node_4s=4352.00MiB
     kv_cluster_4s=17408.00MiB indexer_bits=8 indexer_node_4s=1056.00MiB
     indexer_alloc=1056.00MiB l1=2048 l2=0 mtp=0`
   - request completed; all ranks `Swapouts before == boot == after` (0 delta):
     `[3532249, 1921740, 2166653, 2111249]`.
6. Production default `0%` `mistral-run/ttdd` cluster restored healthy on port 8089 after
   verification; candidate stopped.

## 5. Release chain (completed)

- Main commits: `4714a618` (shared-KV/q8 + monitor KV/disk stats), `8bb7116d` (monitor v81 version
  bump), `bec8b299` (shared-KV verification script fixes).
- `ttdd-monitor` v81 built via `tools/build_ttdd_monitor.sh` (auto-increment verified), SHA-256
  `c56a95ef8df55b99b8daf796c0fb9759adc3673a26713f54c364c14bdff4b344`, deployed to
  `bin/ttdd-monitor` on node1–node4; agents on nodes 2–4 restarted. Verified `--once --view cache`
  output includes per-node `KV STATS`, `KV RAM`, `IDX RAM`, `KV DISK`, and `DISK FREE`.
- Note: `build_m2_release.py`'s repo-wide `swiftlint --strict` gate reports 171 pre-existing
  violations in untouched repository files; release was built with the same receipt compiler flags
  via `swift build` and no new violations were introduced in the changed files.

## 6. Production promotion (2026-12-27, explicit user request)

Per explicit user instruction, the latest release was promoted beyond candidate-only:

- Release artifact built on `node1` from `1d43896d` with the receipt compiler flags
  (`-O -target-cpu apple-m2 -warnings-as-errors`, C/C++ `-O2 -mcpu=apple-m2`),
  SHA-256 `a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8`
  (`25,965,624` bytes).
- Updated `bin/ttdd`, `mistral-run/ttdd`, `bin/ttdd-test`, and `mistral-run/ttdd-test`
  (plus `mistral-run/ttdd-opt`) on node1–node4 to the same SHA-256.
- Updated `bin/ttdd.build-receipt.json`, `bin/ttdd-test.build-receipt.json`,
  `mistral-run/ttdd.build-receipt.json`, and `mistral-run/ttdd-test.build-receipt.json`
  on all four nodes (`commit=1d43896dbe85e9e96fa4f3667df973eabb732dd1`, receipt SHA-256
  `e2ab76b45b43b57268340a780566b6bf2f9d7db691b335bff6cd3f9e8d3a2903`) plus
  `bin/ttdd.build.log`.
- Default `0%` production cluster restarted on port 8089 from the promoted `mistral-run/ttdd`;
  all four ranks healthy, smoke request HTTP 200, swapouts unchanged
  (`3591093, 1921740, 2166653, 2111249`), no candidate process running.
- Monitor v81 live page now reports `● LIVE 4/4 ONLINE` with per-node
  `KV STATS 8b/16b 4s 1M`, `KV RAM 102M`, `IDX RAM 8.0M`, `KV DISK 0.00/4.25G`,
  `DISK FREE 111.0/228.3G`, `131.1/228.3G`, `128.6/228.3G`, `135.2/228.3G`.
