# MXFP4 32×32 Swizzled Tile Prototype — Report

Status: **side prototype only (no V3 packer/runner integration)**. Completed on **node1** (`Apple M2`, macOS 27.3.1, 8 GiB, Swift 6.4.4) using standalone prototype binaries. Production and `src-v2` were not modified; no four-node gates were run; no background processes remain.

Artifacts and raw logs: `results/results_node1.txt`, `results/slice_meta_node1.json`, `results/mtltensor_probe_node1.txt`.
Node1 copy lives at `/Users/node1/Downloads/TTDD/mxfp4_tile_proto/`.

## 1. Inspected V2 MXFP4 format and current kernels

### Raw slice layout (confirmed in `V3/Sources/TTDDv3/V3Codecs.swift`, `V3Formats.swift`, and `V3/Sources/MetalBackendV2/BimodalLatentMoEShaders.swift`)

`mxfp4SliceBytes = 835,584` (`816 KiB`, `51 × 16,384 B`), one `moeOrdinal` rank-local expert slice:

| Region | Offset | Geometry | Row stride | Bytes |
|---|---:|---|---:|---:|
| `w1` | `0` | `1,024 rows × 768 cols`, `24` G32 blocks/row | `24 × 17 = 408 B` | `417,792` |
| `w2` | `417,792` | `768 rows × 1,024 cols`, `32` G32 blocks/row | `32 × 17 = 544 B` | `417,792` |

Each G32 block is `17 B`: `16 B` packed nibbles + `1 B` E8M0 scale. Nibbles are low-nibble-first (`nibble[2j] = byte[j] & 0xF`, `nibble[2j+1] = byte[j] >> 4`) using E2M1 codes (`0,0.5,1,1.5,2,3,4,6` with sign bit); scale is `as_type<float>(uint(e) << 23)`.

Selected source slot on node1 (`manifest_v2.json`: `rank: 0`, `nodeName: node1`): `moeOrdinal 0`, `blockIndex 3`, `expertID 173`, `fileOffset 0`, `byteCount 835,584`, `isMXFP4: true`.

### Current MXFP4 routed-expert entry points

Dedicated split-MXFP4 PSOs (the benchmark baseline):
- `v2_bimodal_moe_w1_mxfp4_fast` — buffers: `0 expertArena`, `1 allCodebooks`, `2 zLatentBF16`, `3 activeBuckets`, `4 compactedPairs`, `5 intermOut`, `6 V2MoEDispatchParams`; grid `(16, numActive)`, 128 threads/TG. `count <= 2` uses 16-lane-per-row scalar dot; `count >= 3` uses `BN=64, BK=32` `simdgroup_matrix` MMA with 16-row `tBase` chunks.
- `v2_bimodal_moe_w2_mxfp4_fast` — buffers: `0 expertArena`, `1 allCodebooks`, `2 intermIn`, `3 activeBuckets`, `4 compactedPairs`, `5 effectiveWts`, `6 pairLatentOut`, `7 params`; grid `(12, numActive)`, 128 threads/TG. `count == 1/2/3..4` scalar paths; `count >= 5` MMA path.
- Entry points: `BimodalLatentMoEPipelines.w1MXFP4OnlyPSO` / `w2MXFP4OnlyPSO`, dispatched by `encodeSplitRoutedW1W2Direct` (two dispatches for the MXFP4 pair). Unified `v2_bimodal_moe_w1_sqrelu` / `v2_bimodal_moe_w2_per_pair` (and `*_coalesced`) also carry `format == 1` branches for mixed-format layers.

## 2. Tile artifact format and lossless converter

`convert_mxfp4_tile.py` reads one slot from `experts_hot_v2.bin` via `manifest_v2.json`, emits raw + tiled slices, and verifies the inverse transform byte-for-byte.

Tile artifact (`835,584 B`, **exactly the same size, zero padding**; every plane/tile 128 B aligned):

| Plane | Offset | Contents | Bytes |
|---|---:|---|---:|
| `w1` nibbles | `0` | `768` tiles (`32` row-tiles × `24` col-tiles) × `512 B` | `393,216` |
| `w2` nibbles | `393,216` | `768` tiles (`24` row-tiles × `32` col-tiles) × `512 B` | `393,216` |
| `w1` scales | `786,432` | `768` tiles × `32 B` = `4` scale tiles per `128 B` | `24,576` |
| `w2` scales | `811,008` | `768` tiles × `32 B` = `4` scale tiles per `128 B` | `24,576` |

- Tile index = `rowTile * colTiles + colTile`.
- Nibble tile: `32 rows × 16 B` contiguous (`rowInTile * 16`), one G32 block per row = `512 B`.
- Scale tile: `32 B` contiguous, byte `rowInTile` is that row's E8M0 scale; 4 consecutive scale tiles = `128 B`; both scale planes are multiples of `128 B`; all plane offsets are multiples of `128 B` (and `393,216` / `24,576` divisible by 128).
- Exact bits preserved: converter roundtrip `tile -> raw == raw` passed (`losslessRoundtrip: true`).
- Raw SHA-256: `5bde885da867166a19ec491ed9258c08c645a0808cb1a29a4c89ab858f8f41e8`
- Tile SHA-256: `37ec83ddcf8ecfa4d94a8941ad5152473f2baafabcff59a6be7f274c2324d3d7`
- Distinct scale byte values: `49` (no requantization).

## 3. Prototype kernels and bit-exactness

`tile_shaders.metal` adds `proto_tile_w1_mxfp4_fast` / `proto_tile_w2_mxfp4_fast`, compiled together with unchanged production bootstrap + Bimodal MoE sources extracted by `extract_baseline_shaders.py`. The kernels intentionally mirror the baseline arithmetic and reduction order (same scalar/MMA thresholds, same LUT decode, same `fma`, same `simd_shuffle_xor` tree and MMA `kk` order), changing only weight addressing (`uint2` 8-byte row loads from 512 B tiles; MMA staging reads two contiguous 512 B tiles per block instead of strided 408/544 B rows). Barrier structure and dispatch count are unchanged (`2` dispatches: W1 + W2; no barrier reduction).

**Bit-exactness: PASS for all M = 1, 4, 6, 20** — full `intermOut` and `pairLatentOut` buffers compared byte-for-byte (`memcmp`-equivalent), `first_diff = -1` on both buffers; deterministic BF16 inputs and effective weights. Non-zero output counts matched (e.g. M=20: `interm=6,489`, `out=15,360` non-zero floats). No failures in any run.

## 4. Measurements (node1, Apple M2)

Exact commands (see `run_on_node1.sh`):

```bash
# on node1, in /Users/node1/Downloads/TTDD/mxfp4_tile_proto
python3 convert_mxfp4_tile.py \
  --manifest /Users/node1/Downloads/TTDD/models/mistral5nano-v2/node1/manifest_v2.json \
  --experts-file /Users/node1/Downloads/TTDD/models/mistral5nano-v2/node1/experts_hot_v2.bin \
  --out-dir /Users/node1/Downloads/TTDD/mxfp4_tile_proto/artifacts
python3 extract_baseline_shaders.py \
  --src-root /Users/node1/Downloads/TTDD/src-v2 \
  --out /Users/node1/Downloads/TTDD/mxfp4_tile_proto/baseline_shaders.metal
swiftc -O main.swift -o mxfp4_tile_bench -framework Metal -framework Foundation
./mxfp4_tile_bench baseline_shaders.metal tile_shaders.metal artifacts run
clang -fobjc-arc -O2 -framework Metal -framework Foundation mtltensor_probe.m -o mtltensor_probe
./mtltensor_probe
```

`main.swift` uses one active MXFP4 bucket with `bucket.count = M` (M token pairs for that expert; pairs `0,10,...,(M-1)*10`), deterministic BF16 latent inputs, deterministic weights, and identical descriptors/grids for baseline and tile. Times are `MTLCommandBuffer.gpuEndTime - gpuStartTime` (µs); `batched50` encodes 50 serial W1+W2 pairs in one command buffer (steady-state kernel time per pair), `single` is one pair per command buffer (24 alternating trials). `p50` is the median.

### Resident (warm) — key table

| M | Mode | Path | min µs | p50 µs | p95 µs | eff. GB/s (weights) | dispatches | tile/baseline p50 speedup |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | batched50 | baseline | 33.40 | 43.83 | 52.61 | 19.06 | 2 | |
| 1 | batched50 | tile | 32.06 | 42.38 | 54.79 | 19.72 | 2 | **1.034×** |
| 1 | single | baseline | 75.87 | 79.13 | 81.08 | 10.56 | 2 | |
| 1 | single | tile | 73.13 | 75.25 | 76.17 | 11.10 | 2 | 1.051× |
| 4 | batched50 | baseline | 108.74 | 110.03 | 110.06 | 7.59 | 2 | |
| 4 | batched50 | tile | 106.06 | 106.60 | 106.75 | 7.84 | 2 | **1.032×** |
| 4 | single | baseline | 130.38 | 133.96 | 134.21 | 6.24 | 2 | |
| 4 | single | tile | 128.25 | 131.17 | 131.50 | 6.37 | 2 | 1.021× |
| 6 | batched50 | baseline | 100.20 | 100.84 | 100.88 | 8.29 | 2 | |
| 6 | batched50 | tile | 99.15 | 99.47 | 100.04 | 8.40 | 2 | **1.014×** |
| 6 | single | baseline | 114.88 | 116.21 | 116.54 | 7.19 | 2 | |
| 6 | single | tile | 114.37 | 119.58 | 119.88 | 6.99 | 2 | 0.972× |
| 20 | batched50 | baseline | 210.15 | 210.93 | 211.01 | 3.96 | 2 | |
| 20 | batched50 | tile | 201.83 | 204.76 | 204.79 | 4.08 | 2 | **1.030×** |
| 20 | single | baseline | 218.46 | 222.63 | 224.25 | 3.75 | 2 | |
| 20 | single | tile | 219.50 | 226.88 | 228.00 | 3.68 | 2 | 0.981× |

### NVMe-streamed (`F_NOCACHE`, `F_RDAHEAD=0`)

Pure pread of the same pooled artifact file at adjacent 835,584-byte offsets (raw offset 0, tile offset 835,584; 24 slices/pass, 3 alternating passes after warmup, 2 FDs, median of pass p50s):

| Format | qd | pread p50 µs | effective GB/s |
|---|---:|---:|---:|
| raw | 1 | 88.17 | 10.74 |
| raw | 2 | 107.92 | 14.84 |
| raw | 4 | 179.08 | 17.47 |
| tile | 1 | 100.62 | 9.40 |
| tile | 2 | 125.71 | 13.00 |
| tile | 4 | 230.92 | 14.38 |

Both formats are exactly `835,584 B`; pread throughput is the same within SSD/run-to-run variance (repeat runs ranged ~14–17 GB/s at qd4, with order- and warm-up-dependent swings; no byte reduction is possible from a layout that preserves exact bits).

End-to-end streamed (pread into shared MTLBuffer + one W1+W2 pair per slice):

| M | Mode | Path | min µs | p50 µs | p95 µs | eff. GB/s | dispatches | speedup |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | seq_qd1 | baseline | 282.04 | 289.54 | 297.04 | 2.89 | 2 | |
| 1 | seq_qd1 | tile | 284.00 | 302.50 | 313.21 | 2.76 | 2 | 0.957× |
| 1 | overlap_qd4 | baseline | 248.67 | 261.17 | 275.33 | 3.13 | 2 | |
| 1 | overlap_qd4 | tile | 255.38 | 280.54 | 291.92 | 2.97 | 2 | 0.931× |
| 4 | seq_qd1 | baseline | 473.25 | 483.75 | 488.46 | 1.73 | 2 | |
| 4 | seq_qd1 | tile | 450.25 | 484.46 | 496.92 | 1.74 | 2 | 0.999× |
| 4 | overlap_qd4 | baseline | 405.17 | 421.58 | 435.29 | 1.93 | 2 | |
| 4 | overlap_qd4 | tile | 404.04 | 417.46 | 448.50 | 1.94 | 2 | 1.010× |
| 6 | seq_qd1 | baseline | 403.08 | 428.25 | 456.54 | 1.95 | 2 | |
| 6 | seq_qd1 | tile | 385.21 | 412.29 | 418.17 | 2.05 | 2 | 1.039× |
| 6 | overlap_qd4 | baseline | 354.83 | 377.92 | 391.12 | 2.18 | 2 | |
| 6 | overlap_qd4 | tile | 358.12 | 373.17 | 403.25 | 2.17 | 2 | 1.013× |
| 20 | seq_qd1 | baseline | 492.58 | 514.96 | 519.62 | 1.63 | 2 | |
| 20 | seq_qd1 | tile | 487.08 | 509.71 | 526.04 | 1.64 | 2 | 1.010× |
| 20 | overlap_qd4 | baseline | 462.04 | 480.62 | 496.79 | 1.70 | 2 | |
| 20 | overlap_qd4 | tile | 461.29 | 479.04 | 487.67 | 1.73 | 2 | 1.003× |

`seq_qd1`: one F_NOCACHE pread of 835,584 B + one W1+W2 command buffer per trial. `overlap_qd4`: 24 slices, 2 FDs, 4-slot ring, asynchronous F_NOCACHE preads (up to queue depth 4) overlapped with GPU command buffers; p50/min above are per-slice GPU-stage intervals, `gbps` is computed from total wall time including pread overlap. Single-slice streamed wall is dominated by ~200 µs command-buffer commit/wait overhead plus pread (~0.1–0.3 ms), so GPU layout differences are hidden; bytes read are identical either way.

## 5. MTLTensor / MPP probe on node1 (Apple M2)

`mtltensor_probe.m` (compiled and run on node1; output in `results/mtltensor_probe_node1.txt`):

- Device: `Apple M2`, `apple7=1 apple8=1 apple9=0 apple10=0 metal4=1` (Apple M2 is Apple8, not Apple9; no tensor-op GPU family).
- `MTLTensorDescriptor` objects for `MTLTensorDataTypeMetalFloat4E2M1` (single-plane compute+ML) and MXFP4 data + `MetalFloat8UE8M0` auxiliary scales (`blockFactors 32×1`) can be created (`newTensorWithDescriptor:error:` returns non-nil), **but**:
  - `tensorSizeAndAlignWithDescriptor:` **SIGSEGV (exit 139)** on this M2 for the FP4 descriptor (`./mtltensor_probe --size-align` reproduces).
  - A MetalPerformancePrimitives `mpp::tensor_ops::matmul2d` shader does not compile: the `mpp`/`tensor_ops` declarations are compiled out on this target (`__HAVE_TENSOR__` not enabled for Apple8), e.g. `error: use of undeclared identifier 'mpp'`; `metal::execution_simdgroup` also absent.
- Result: **MTLTensor/MPP path is not usable on node1's M2** (API shell exists in macOS 27/Xcode 27, but FP4 tensor size query crashes and MPP tensor_ops shader compilation is unavailable). No MPP benchmark result exists; a future Apple9+ node could re-probe with the same file.

## 6. Pros / cons and go/no-go

### Pros
- Lossless, zero-padding 32×32 tile artifact is exactly the same `835,584 B`; bit-exact output verified for all tested M.
- All plane offsets and tiles are 128 B aligned; 512 B nibble tiles are contiguous row-major G32 blocks, and 4 scale tiles form 128 B.
- MMA staging (`64 rows × 32 cols`) becomes two contiguous 512 B tiles instead of gathering 16 B from each of 64 strided rows (`408/544 B` row stride); explicit `uint2` 8 B loads are naturally aligned.
- Same-format replacement of only the existing 1,472 MXFP4 hot slots does **not** reduce cache-slot capacity.

### Cons
- Resident steady-state kernel p50 gain is only **+1.4% to +3.4%** (`M=4 +3.2%`, `M=20 +3.0%`, `M=1 +3.4%`, `M=6 +1.4%`); single-invocation results are mixed (`M=1 +5.1%`, `M=4 +2.1%`, `M=6 -2.8%`, `M=20 -1.9%`).
- No reduction in dispatch count (still 2: W1+W2) or barrier count; mixed-format production paths still need separate format branches unless fused (not attempted).
- NVMe bandwidth is unchanged (same `835,584 B` per slice); streamed single-slice wall is dominated by pread + command-buffer latency and shows no consistent gain (−4% to +4% noise).
- Separated scale plane adds a second load stream; in the V2 raw layout the E8M0 byte sits in the same 17 B record, and for scalar GEMV the 17 B-block row layout is already dense/coalesced. The MMA path is compute/barrier-bound, not raw-load-bound, explaining the small gain.
- Converting HOBBIT `557,056 B` experts to MXFP4 `835,584 B` is ~1.5× larger and would shrink V3's ~3,794 adaptive Tier-1 slots by roughly one third (~2,529); this prototype is not a capacity win and must not be applied to HOBBIT slots.
- MTLTensor/MPP is unavailable/crashing on M2 (Apple8), so no tensor-accelerator shortcut on this hardware.

### Go / no-go threshold
Required: bit-exact outputs **and** ≥15–20% kernel/bandwidth improvement (or fewer GPU dispatches/barriers) **without** reducing cache-slot capacity.

- Bit-exact: **PASS** (all M=1,4,6,20).
- Speedup: **FAIL** (max ~3.4% steady-state resident p50; no ≥15–20% case, no consistent NVMe gain).
- Dispatches/barriers: **FAIL** (2 dispatches and same barrier structure on both paths).
- Capacity: unchanged only for same-size MXFP4 replacement; converting HOBBIT would reduce capacity.

**Recommendation: NO-GO for adopting the 32×32 separated-plane tile format in the V3 packer/runtime.** Keep the existing V2 raw MXFP4 layout. The prototype shows the tile format can be lossless and bit-exact, but the memory-layout win is only ~1–3% because the current row-interleaved format is already well coalesced for GEMV and the MMA path is dominated by staging/barriers rather than layout. Revisit only if a future design eliminates barriers or uses a different kernel algorithm/fusion (e.g., W1+W2 fusion or Apple9+ MPP/MTLTensor path), or accepts non-bit-exact arithmetic after revalidating the quality gate.
