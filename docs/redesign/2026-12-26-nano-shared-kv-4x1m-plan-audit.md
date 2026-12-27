# Audit: Mistral 5 Nano 4×1M-Context Cluster-Shared KV Plan (2026-12-26)

Audit scope: `docs/redesign/2026-12-26-nano-shared-kv-4x1m-plan.md`.
Verdict: **approve with corrections** — the plan's core decision (DCP-shared KV on local NVMe +
q8 indexer compression + opt-in shared-KV profile) is sound and avoids an infeasible/redundant
cross-node KV row transport. The corrections below are mandatory for implementation.

## A1. Geometry and byte arithmetic — verified

Checked against `Sources/Package/Mistral5NanoGeometry.swift`,
`models/mistral5nano-fast/cluster.json` on `node1`, `NanoQualityLossProfile.swift`, and
`NanoSparseKVStore.swift`:

- `contextLength = 1_048_576`; 8 sparse blocks (`3,7,12,17,22,27,32,36`); DCP `position % 4 == rank`.
- `q8Group64` half-row = `4 × (64 B + 2 B scale + 2 B bias) = 272 B`; full row = `544 B`;
  `q4Group64` full row = `288 B`; BF16 = `1,024 B`.
- 4×1M q8 KV = 4 × 262,144 × 544 × 8 = **18,253,611,008 B = 17.0 GiB cluster = 4.25 GiB/node**.
- Indexer BF16 = 4 × 262,144 × 256 × 8 = **8,589,934,592 B = 8.0 GiB cluster = 2.0 GiB/node**.
- q8 indexer = keys `1 GiB/node` + FP32 scales `32 MiB/node` = **1.031 GiB/node**.
- No arithmetic correction required.

## A2. Full-RAM KV sharing is correctly rejected — verify with live memory

Measured on nodes during the golden baseline: 8 GiB RAM, wired ~5.44 GiB, compressor ~696 MiB,
anonymous ~774 MiB, free ~100 MiB, and 4-stream cells already swap `~15–425 MiB/node` at short
context. Reclaimable cache: L1 ~2.6 GiB + L2 ~0.33 GiB + MTP ~0.2 GiB. Adding full-RAM 4-bit KV
(2.25 GiB) + q8 indexer (1.03 GiB) = 3.28 GiB/node cannot fit with zero-swap margin and a useful L1
cache; 8-bit KV (4.25 GiB) is strictly impossible. **Accept rejection of remote/full-RAM KV row
storage.**

Audit clarification required in code/docs: DCP already stores each KV row exactly once across the
four nodes (1/4 each) and each rank computes the exact partial attention over its owned rows;
TB4Net only exchanges the stage/partial records. Any row-level cross-node transfer would add
~4.7–8.9 MiB/step at 4×1M with no total-memory reduction. Do not implement it.

## A3. q8 indexer key compression — mandatory safeguards

1. **Precision resolution must be single-sourced.** Add one helper (e.g.
   `Mistral5NanoIndexerKeyStorage.resolvedPrecision`) reading `TTDD_NANO_INDEXER_BITS` (`8|16`),
   defaulting to q8 only when `TTDD_NANO_SHARED_KV=1`; every constructor (`NanoSessionState`,
   `NanoSessionSlot.makeFourSlots`, `NanoMTPDraftEngine`, `Mistral5NanoSparseMQADCP`) must use it.
2. **Cache identity must include indexer precision.** Add `idx=<bits>` to
   `NanoQualityLossProfile.canonicalCacheTag` (or the engine profile tag) so BF16 and q8 prefix
   snapshots can never be mixed. Snapshot shape validation (`count == rows × 128` `UInt16`) remains
   valid because q8 snapshots pack 128 INT8 + FP32 scale into the first 66 `UInt16` of each row.
   Snapshot round-trip must be bit-exact (packed q8, not BF16-dequantized).
3. **Quantization rule must be identical on CPU and GPU.** Round the normalized key to BF16
   precision first (`nano_round_bf16_f32` on GPU — including inside the `maxAbs` pass —, BF16
   UInt16 input on CPU; the FP32 CPU path rounds via `BF16.fromFloat`/`BF16.toFloat`), then
   symmetric INT8 by **reciprocal multiply** (as implemented, not divide-by-scale):
   `scale = maxAbs / 127.0` (or `1.0` for all-zero), `inv = 127.0 / maxAbs` (or `0.0`),
   `q = clamp(rint(v * inv), -127, 127)` using round-to-nearest-even (`rint` in Metal,
   `.rounded(.toNearestOrEven)` in Swift). Quantizing with `v * (127.0/maxAbs)` rather than
   `v / scale` is deliberate — it is a single division per row instead of per element and is the
   exact formulation the CPU/GPU byte-parity tests validate. Dequantization `q * scale` in the
   score kernels is an **approximate reconstruction**, not an exact inversion (INT8 rounding plus
   FP32 scale rounding). GPU kernels read FP32 `sparseIdxKeyNormBuf` directly for decode (replacing
   the old `bf16PackRowsPSO` write, so no extra dispatch) and BF16 staging for indexed/batch paths.
4. **Bind q8 buffers at offset 0**; pass destination row indices via constants (avoid
   non-256-byte-aligned `setBuffer(offset:)` bindings). `keysBuffer` stride 128 B, `scalesBuffer`
   stride 4 B.
5. **All write/read sites must be updated.** Audit inventory:
   - CPU memcpy writes: `NanoDistributedBackend.swift` 6649/6712/7155/9751; `NanoMultiSessionEngine.swift`
     3046/3884/3941/4107; `NanoMTPDraftEngine.swift` 1503/1748/1820/2040 →
     `appendOwnedRowBF16(_:)`.
   - GPU pack writes: `NanoDistributedBackend.swift` 4434/8397 (direct store write) and
     9171/9231 + `copyBF16RowsIndexedPSO` → q8 pack kernels; `Mistral5NanoSparseMQADCP.swift`
     226/298/367/429 → `nano_indexer_q8_pack_f32_rows`.
   - Score sites: `NanoDistributedBackend.swift` 4529/6740/7204/9171/9231;
     `NanoMultiSessionEngine.swift` 3126/3497/3963/4133; `NanoMTPDraftEngine.swift` 1845/2064;
     `Mistral5NanoSparseMQADCP.swift` 437 (`Mistral5NanoIndexer.encodeCandidates` q8 overload).
   - `Mistral5NanoSparseMQADCP` clear-buffer uses `maximumRows × 128 × 2` at line 163; update for
     q8 / avoid host memset.
   - `Mistral5NanoIndexer` legacy shader library needs a q8 score kernel or q8 overloads.
6. **Tests required before release**: q8 score vs BF16 oracle tolerance/top-k recall; CPU vs GPU
   quantizer parity; exact snapshot/restore/clone/trim; both precisions through existing
   `NanoDistributedBackendTests` and `Mistral5NanoSparseMQADCP` tests.
7. **Default path invariance**: when `TTDD_NANO_SHARED_KV` and `TTDD_NANO_INDEXER_BITS` are unset,
   precision is BF16 and existing dispatch/buffers/snapshots remain byte-identical.

## A4. Shared-KV memory profile — tune empirically before claiming zero-swap

Plan proposes `TTDD_NANO_SHARED_KV=1`: q8 indexer default, `L1 = min(computed, 2,048)`, `L2 = 0`,
MTP off unless explicitly set. This is a starting point, not a verified gate. Acceptance requires a
4-node boot with `TTDD_NANO_SHARED_KV=1 TTDD_NANO_INDEXER_PREALLOC=1` (pre-growing all active
slot/indexer buffers to `ceil(1,048,576/4) = 262,144` rows; 1.03 GiB/node) and
`Swapouts` `before == boot == after` during a short 4-stream request. If swap is nonzero, lower the
default L1 cap (e.g. 1,856 or 1,536) and record the measured setting; keep `TTDD_NANO_L1_SLOTS`
override. `TTDD_NANO_INDEXER_PREALLOC` is a verification hook only (default off) and must not
change inference results.

## A5. Other findings

- **Free-RAM claim**: `NanoSparseKVStore` hot rings stay at 4,096 rows/rank/store (68 MiB/node);
  do not enlarge them in this change. Indexer trim on slot release must release both q8 keys and
  scales (`resetAndTrim`).
- **MTP**: disabling MTP by default in shared-KV mode is acceptable for 4×1M; if user forces
  `TTDD_NANO_MTP=1`, telemetry must show the extra ~160–224 slots + MTP indexer buffers; no silent
  auto-disable when explicitly set.
- **Telemetry**: add one `NANO_SHARED_KV` startup line and include `indexer_bits` and
  `indexer_bytes_max` in residency diagnostics; no monitor version bump is needed (no UI change).
- **Golden baseline interference**: do not build on `node1` or stop/restart the cluster while the
  24-cell golden baseline runner (`PID 13811`) is active; wait for its completion and production
  restore. Only the source tree on the MacBook is edited meanwhile.
- **Release chain**: rebuild release on `node1` from the new commit, copy to
  `mistral-run/ttdd-opt` on all four nodes with SHA-256 verification; never touch
  `mistral-run/ttdd`, `bin/ttdd`, or `ttdd-test` receipts.

## Required plan amendments

1. Add A3.1/A3.2 (precision resolution + cache-tag identity) and A3.3 (exact quantization rule) to
   the implementation checklist.
2. Replace "zero-swap is plausible" with the explicit preallocate + zero-swap acceptance gate in A4.
3. State that q8 snapshots remain wire-compatible in shape (`rows × 128` `UInt16`) and exact.
4. Add the full write/read site inventory to the code audit checklist.
