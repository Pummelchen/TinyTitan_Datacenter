# TTDD optimized prefill Metal operators — node2 evidence

## Status and scope

- Base: `77013444ba3dd59d21f3f91d49d1ee8956b2285f`.
- Local commit: `3a742616c8c661644f069a1757e40facccb311db` (`feat: add optimized prefill Q8 and Q4 GEMM`).
- Machine: node2, Apple M2 (10 GPU cores), macOS 27.2.1, Swift 6.4.2.
- Changed only `Sources/MetalBackend/{MetalContext,Shaders,PrefillOperations,PrefillExpertBatch}.swift` and `Tests/MetalBackendTests/PrefillGEMMTests.swift`.
- No real models, other nodes, Package.swift/Runtime/CLI/docs edits, push, publication, or subagents.

## Implementation

- `gemm_q8_g64_inline`: four-token register tiles per Q8 row, 68-byte group-64 tiles, BF16 scale/bias, FP32 accumulation, fixed group/lane SIMD reduction, checked dimensions/offsets/ranges.
- `PrefillExpertBatchPlan`: first-use expert union, cross-token deduplication, per-token duplicate rejection, miss sentinels, and hidden scratch proportional to actual hits. Its duplicate/miss fixture uses 768 hidden floats (3072 bytes), not a dense 1152-float token/union allocation.
- `prefill_q4_gate_up_swiglu`: unique-expert grid, four-hit register tiles, 36-byte Q4 group-64 tiles, 128/192 channels.
- `prefill_q4_down_accum`: original per-token route order, weighted FP32 accumulation, zero for misses, no atomics; exact descriptor and slab range validation.

## Correctness and tests

- Test-first red evidence: missing Q8 API (`q8-red.log`), missing Q4 types (`q4-red.log`), and negative Q4 slab offset regression (`q4-negative-offset-red.log`).
- Final focused debug `swift test --filter PrefillGEMMTests`: 11 tests, 9 passed, 2 opt-in benchmarks skipped, 0 failures; no warnings.
- Full release `swift test -c release`: 152 tests, 148 executed and 4 intentionally skipped, 0 failures; 0 `warning:` and 0 `error:` lines. Logs: `full-release.log`.
- Independent FP64 oracle maximum absolute errors: Q8 `3.2146954254130833e-06` for each batch 1/2/3/5/8/9; Q4 maxima by batch 1/2/3/4/5 were `8.87725240539261e-10`, `1.7014314696722765e-09`, `2.1479279813108043e-09`, `1.5265324310176354e-08`, `6.946216477010658e-09`.
- Repeated-output tests are bitwise deterministic. Input-offset tests cover rows 2051 and 2052; the full Metal suite also passes the existing QSA visible-key 2051/2052/2055 boundary test.
- The initial unoptimized full debug run was deliberately stopped after 37 minutes in CPU-heavy Runtime reference tests; it is not reported as a pass. The complete release suite above is the final full result.

## Paired performance on clean commit

Method: seven interleaved rounds per operator, alternating order, existing decode kernel as the carried baseline, all outputs checked bitwise equal. Times include command submission and completion. These are synthetic primitive measurements, not model-throughput claims.

### Q8: 128 tokens, 256 rows, K=2560

```text
Q8_BENCH round=0 tokens=128 rows=256 K=2560 decode_ms=1.837875 batch_ms=0.903291 speedup=2.034643320923158 bit_exact=true
Q8_BENCH round=1 tokens=128 rows=256 K=2560 decode_ms=1.765584 batch_ms=0.82975 speedup=2.127850557396806 bit_exact=true
Q8_BENCH round=2 tokens=128 rows=256 K=2560 decode_ms=1.7965 batch_ms=0.922917 speedup=1.9465455723537437 bit_exact=true
Q8_BENCH round=3 tokens=128 rows=256 K=2560 decode_ms=1.879375 batch_ms=0.879 speedup=2.1380830489192264 bit_exact=true
Q8_BENCH round=4 tokens=128 rows=256 K=2560 decode_ms=1.849916 batch_ms=0.901916 speedup=2.051095667445749 bit_exact=true
Q8_BENCH round=5 tokens=128 rows=256 K=2560 decode_ms=1.864042 batch_ms=0.879333 speedup=2.1198362850023824 bit_exact=true
Q8_BENCH round=6 tokens=128 rows=256 K=2560 decode_ms=1.825584 batch_ms=0.947375 speedup=1.9269919514447815 bit_exact=true
```

Mean decode `1.831268 ms`; mean batched `0.894797 ms`; mean per-round speedup `2.049292x` (range `1.926992–2.138083x`). Q4 shows warm-run drift, so all rounds are retained above.

### Q4: 32 tokens, 10 unique slices, 320 hits, 204800 hidden bytes, K=2560

```text
Q4_BENCH round=0 tokens=32 union=10 hits=320 hidden_bytes=204800 decode_ms=13.844833 batch_ms=6.7885 speedup=2.0394539294394933 bit_exact=true
Q4_BENCH round=1 tokens=32 union=10 hits=320 hidden_bytes=204800 decode_ms=13.399625 batch_ms=6.075166 speedup=2.205639319156053 bit_exact=true
Q4_BENCH round=2 tokens=32 union=10 hits=320 hidden_bytes=204800 decode_ms=12.691125 batch_ms=5.311875 speedup=2.389198729262266 bit_exact=true
Q4_BENCH round=3 tokens=32 union=10 hits=320 hidden_bytes=204800 decode_ms=11.737959 batch_ms=4.817959 speedup=2.4362928368630783 bit_exact=true
Q4_BENCH round=4 tokens=32 union=10 hits=320 hidden_bytes=204800 decode_ms=11.171209 batch_ms=4.112959 speedup=2.7161002577463087 bit_exact=true
Q4_BENCH round=5 tokens=32 union=10 hits=320 hidden_bytes=204800 decode_ms=11.05075 batch_ms=4.1525 speedup=2.6612281757977123 bit_exact=true
Q4_BENCH round=6 tokens=32 union=10 hits=320 hidden_bytes=204800 decode_ms=10.784417 batch_ms=4.1665 speedup=2.5883636145445816 bit_exact=true
```

Mean decode `12.097131 ms`; mean batched `5.060780 ms`; mean per-round speedup `2.433754x` (range `2.039454–2.716100x`). Q4 shows warm-run drift, so all rounds are retained above.

## Remaining blockers

None within the authorized MetalBackend workstream. Runtime integration, real-model validation, distributed execution, and model-level correctness/performance remain outside this task's scope.
