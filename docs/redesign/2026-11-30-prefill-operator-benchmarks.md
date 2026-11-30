# Prefill operator benchmark evidence (node2)

## Scope and provenance

- Evidence date: 2026-11-30.
- Machine: node2, Apple M2, arm64, macOS 27.2.1 (26B131), Apple Swift 6.4.2.
- Repository: `/Users/node2/Downloads/TTDD/project`.
- Benchmarked source commit: `3a742616c8c661644f069a1757e40facccb311db` (`feat: add optimized prefill Q8 and Q4 GEMM`). Its parent is `77013444ba3dd59d21f3f91d49d1ee8956b2285f`.
- The benchmark run used the clean committed tree at that commit. No real model, Runtime integration, distributed execution, or model-throughput claim is part of this evidence.
- Tracked original operator report: `benchmark/results/2026-11-30/prefill/report.md`. Final raw timing log: `benchmark/results/2026-11-30/prefill/benchmark-final-3a742616.log`, SHA-256 `2904a2377f09d7aeae4b9b09c96f0ee5db52b66d6d89cf1dc538025c552d8681`.
- The tracked artifacts were copied byte-for-byte from `.build/ttdd-prefill/`; the source directory remains intentionally ignored. `benchmark/results/2026-11-30/prefill/SHA256SUMS.txt` authenticates the original report, final paired timing log, focused debug log, and full-release log. This document preserves all timing rows and the checks needed to interpret them. The earlier `benchmark-precheck.log` is superseded and is not mixed into these aggregates.

## Exact commands

From `/Users/node2/Downloads/TTDD/project`, the final paired timing run was captured with:

```sh
TTDD_PREFILL_BENCHMARK=1 swift test --filter PairedDecodeBenchmark \
  2>&1 | tee .build/ttdd-prefill/benchmark-final-3a742616.log
```

The correctness runs recorded in the accompanying raw logs were:

```sh
swift test --filter PrefillGEMMTests \
  2>&1 | tee .build/ttdd-prefill/focused-final-debug.log
swift test -c release \
  2>&1 | tee .build/ttdd-prefill/full-release.log
```

The timing log identifies commit `3a742616` in its filename and contains both passing benchmark tests followed by all 14 raw `*_BENCH` records. The implementation is in `Tests/MetalBackendTests/PrefillGEMMTests.swift` at that commit: `testInlineQ8GEMMPairedDecodeBenchmark` and `testSlicedQ4ExpertBatchPairedDecodeBenchmark`.

## Method

Each operator has seven interleaved rounds. Even rounds run decode then prefill; odd rounds run prefill then decode. Each side is warmed up once before round 0. `decode_ms` and `batch_ms` are wall-clock intervals around command submission and `waitUntilCompleted()`. `ratio` is the raw record's `speedup`, calculated as `decode_ms / batch_ms` for that round. No rounds are dropped. The Q4 sequence has visible warm-run drift, which is why the individual rounds and range are retained rather than reporting only a mean.

The decode side is the existing decode operator used as the carried baseline. Q8 compares 128 tokens through 256 rows with K=2560. Q4 compares 32 tokens, 10 unique expert slices, 320 token/expert hits, K=2560, and 204800 bytes of hidden scratch. These are synthetic primitive measurements only.

## Q8 paired timings

128 tokens, 256 rows, K=2560. Times are milliseconds; ratios are decode time divided by batched-prefill time.

| Round | Order | Decode (ms) | Batched (ms) | Ratio | Output identity |
|---:|:---|---:|---:|---:|:---|
| 0 | decode → batch | 1.837875 | 0.903291 | 2.034643320923158 | exact Float equality; `bit_exact=true` |
| 1 | batch → decode | 1.765584 | 0.829750 | 2.127850557396806 | exact Float equality; `bit_exact=true` |
| 2 | decode → batch | 1.796500 | 0.922917 | 1.9465455723537437 | exact Float equality; `bit_exact=true` |
| 3 | batch → decode | 1.879375 | 0.879000 | 2.1380830489192264 | exact Float equality; `bit_exact=true` |
| 4 | decode → batch | 1.849916 | 0.901916 | 2.051095667445749 | exact Float equality; `bit_exact=true` |
| 5 | batch → decode | 1.864042 | 0.879333 | 2.1198362850023824 | exact Float equality; `bit_exact=true` |
| 6 | decode → batch | 1.825584 | 0.947375 | 1.9269919514447815 | exact Float equality; `bit_exact=true` |

Aggregates recomputed from the seven raw rows:

- Mean decode: **1.831268000 ms**.
- Mean batched prefill: **0.894797429 ms**.
- Arithmetic mean of per-round ratios: **2.049292343×**.
- Ratio of mean times: **2.046572712×** (a separate aggregate, not substituted for the mean per-round ratio).
- Per-round ratio range: **1.926991951–2.138083049×**.

## Q4 paired timings

32 tokens, 10 unique slices, 320 hits, 204800 hidden bytes, K=2560. Times are milliseconds; ratios are decode time divided by batched-prefill time.

| Round | Order | Decode (ms) | Batched (ms) | Ratio | Output identity |
|---:|:---|---:|---:|---:|:---|
| 0 | decode → batch | 13.844833 | 6.788500 | 2.0394539294394933 | exact Float equality; `bit_exact=true` |
| 1 | batch → decode | 13.399625 | 6.075166 | 2.205639319156053 | exact Float equality; `bit_exact=true` |
| 2 | decode → batch | 12.691125 | 5.311875 | 2.389198729262266 | exact Float equality; `bit_exact=true` |
| 3 | batch → decode | 11.737959 | 4.817959 | 2.4362928368630783 | exact Float equality; `bit_exact=true` |
| 4 | decode → batch | 11.171209 | 4.112959 | 2.7161002577463087 | exact Float equality; `bit_exact=true` |
| 5 | batch → decode | 11.050750 | 4.152500 | 2.6612281757977123 | exact Float equality; `bit_exact=true` |
| 6 | decode → batch | 10.784417 | 4.166500 | 2.5883636145445816 | exact Float equality; `bit_exact=true` |

Aggregates recomputed from the seven raw rows:

- Mean decode: **12.097131143 ms**.
- Mean batched prefill: **5.060779857 ms**.
- Arithmetic mean of per-round ratios: **2.433753838×**.
- Ratio of mean times: **2.390368972×** (a separate aggregate, not substituted for the mean per-round ratio).
- Per-round ratio range: **2.039453929–2.716100258×**.

## Output-identity evidence

Both harnesses call `XCTAssertEqual` on the complete decode and batched output `[Float]` arrays after warmup and again after every timed round. The Q8 assertion covers all `128 × 256` output floats. The Q4 assertion flattens and compares all 32 decode output vectors against the complete `32 × 2560` batched output. Every printed timing row follows its round's successful assertion and has `bit_exact=true`; both benchmark tests passed.

The raw-log label `bit_exact` therefore means the harness's exact `Float`-array equality assertion passed. The harness does not separately `memcmp` the output buffers; this document does not claim a distinct byte-comparison test. Separate repeated-output correctness tests cover deterministic outputs, and independent FP64-oracle errors are recorded in `benchmark/results/2026-11-30/prefill/report.md`.

## Correctness results and intentional skips

- `swift test --filter PrefillGEMMTests`: 11 tests discovered, 9 executed and passed, 2 intentionally skipped, 0 failures. Raw log SHA-256: `65c4f0bf23c0fbc3791d1f393be2b82e860f5ec256325877a7585386821b8d7a`.
- `swift test -c release`: 152 tests discovered, 148 executed, 4 intentionally skipped, 0 failures. Raw log SHA-256: `7f27385edee9450d4b27e41fb49bab66745606bd52b4f4c67bd9b4951fd5d678`.
- Skipped in both runs: `testInlineQ8GEMMPairedDecodeBenchmark` and `testSlicedQ4ExpertBatchPairedDecodeBenchmark`, because they require the explicit opt-in `TTDD_PREFILL_BENCHMARK=1`. They were subsequently run and passed in the final paired timing command above.
- Skipped only in the full release run: `RealMTPReadDiagnosticTests.testRealBaseAndConvertedLargestOriginalTensorMatch` and `RealMTPReadDiagnosticTests.testRealThreeDimensionalRawReadAboveInt32Limit`, because `TTDD_REAL_MODEL_ROOT` was not set. No real-model diagnostics were run or inferred.

An initial unoptimized full debug run was stopped after 37 minutes in CPU-heavy Runtime reference tests. It is not counted as a pass; the completed release run above is the full-suite result.

## Remaining limits

Runtime integration, real-model validation, distributed execution, and model-level correctness or throughput remain unverified and outside this operator-benchmark scope.
