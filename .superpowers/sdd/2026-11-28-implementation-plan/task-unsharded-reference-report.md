# Unsharded Qwen reference report

## Status

**BLOCKED.** The node1 change implements and tests the strict source/geometry reader, streaming weight store, typed FP16/FP32 session state, deterministic routing/argmax helpers, trace comparison, raw tokenizer wrapper, layer schedule, and CLI validation. `UnshardedModelRunner.forward` deliberately throws `blocked` before reading model weights or mutating state. No model output, numerical parity, or model correctness is claimed. No real model was executed.

Commit: `HEAD` containing this report; the exact hash is returned to the controller. No push was performed.

## Implemented files

- `Sources/Runtime/Qwen38Geometry.swift`: strict real-format source/tokenizer/PLE decoding; exact 48-layer mask, D2560, HC4/320, GDN/QSA/indexer, top10, RoPE, PLE, EOS, and vocabulary checks.
- `Sources/Runtime/UnshardedWeightStore.swift`: resident Q8 inline conversion, BF16 vectors, raw whole-expert Q4 tensor reads, and uncached embedding/LM-head row reads.
- `Sources/Runtime/UnshardedSessionState.swift`: zeroed FP16 four-stream residual, lazy FP32 GDN recurrence/convolution, FP16 QSA KV, current-block raw indexer keys plus finalized pooled eviction, nine-row PLE history and EOS/token history. It does not allocate distributed scratch or KV8 state.
- `Sources/Runtime/UnshardedMath.swift`: FP32 normalized top-k with lower-ID ties, fixed routed slot order, sigmoid-gated shared addition, stable lower-token greedy argmax.
- `Sources/Runtime/UnshardedLayerExecutor.swift`: explicit PLE/HC/GDN-or-QSA/HC/router/routed/shared/HC schedule; only the schedule is implemented.
- `Sources/Runtime/ReferenceTrace.swift`: named shape-checked layer entries, routes, QSA selections, PLE row metadata, final logits, and first-divergence reporting.
- `Sources/Runtime/QwenRawTokenizer.swift`: swift-transformers raw encoding with `addSpecialTokens: false`; no custom BPE or Jinja rendering.
- `Sources/Runtime/ReferenceCommandOptions.swift`: explicit source, mutually exclusive raw prompt/token IDs, and TTDD-contained trace output.
- `Sources/Runtime/UnshardedModelRunner.swift`: fail-closed synchronous API with an explicit operator block list.
- `Sources/CLI/main.swift`: `ttdd reference`; source verification precedes tokenizer/model work and errors are reported as blocked.
- `Sources/Packer/SSDAIReader.swift`: preserve resident quantized tensor bit width, which the previous parser dropped.
- `Package.swift`, `Package.resolved`: pin swift-transformers revision `2fa33e1f5e7131a7fc64c28e6d161dcec0d24820` (1.3.3).
- Tests: `Tests/RuntimeTests/Unsharded{Geometry,Math,StateTrace,Tokenizer,RunnerOptions}Tests.swift` and `Tests/PackerTests/UnshardedWeightStoreTests.swift`.

## TDD evidence

Every production component began with a failing test/build on node1. Logs remain outside the repository under `/Users/node1/Downloads/TTDD/`:

- Geometry RED: `unsharded-geometry-red.log` (missing `Qwen38Geometry`); GREEN: `unsharded-geometry-green.log`.
- Math RED: `unsharded-math-red.log` (missing `UnshardedMath`); GREEN: `unsharded-math-green.log`.
- Negative-logit stability RED: `unsharded-negative-red.log` (`nonFiniteLogits`); GREEN: `unsharded-negative-green.log`.
- State/trace/schedule RED: `unsharded-state-red.log`; GREEN: `unsharded-state-green.log`.
- Real-format synthetic weight store RED: `unsharded-store-red.log`; GREEN: `unsharded-store-green.log`. The test exposed and proved the SSDAI bit-width parser fix.
- Pinned tokenizer RED: `unsharded-tokenizer-red.log`; GREEN: `unsharded-tokenizer-green.log`, known IDs `[2, 0]` from raw `ab a` without special tokens.
- NaN trace-divergence RED: `unsharded-trace-nan-red.log`; GREEN: `unsharded-trace-nan-green.log`.
- Runner/options RED: `unsharded-runner-red.log`; GREEN: `unsharded-runner-green.log`, including blocked-forward state immutability.

## Verification

All commands ran on node1 in `/Users/node1/Downloads/TTDD/project` with `TMPDIR=/Users/node1/Downloads/TTDD/tmp` and `HOME=/Users/node1/Downloads/TTDD/home`.

- `swift test --no-parallel --filter Unsharded`: **15 tests, 0 failures** after the final stability test.
- `swift test --no-parallel`: **118 tests, 0 failures, 2 existing model diagnostics skipped**. Full log: `/Users/node1/Downloads/TTDD/unsharded-full-final.log`.
- `swift run ttdd info`: exit 0; log: `/Users/node1/Downloads/TTDD/unsharded-cli-info.log`.
- Direct CLI outside-trace rejection: exit 1 with `reference blocked: traceOutsideTTDD`; nonexistent source was not read. Log: `/Users/node1/Downloads/TTDD/unsharded-cli-reject.log`.
- `git diff --check`: exit 0.

Existing primitive tests cover nonzero GDN recurrence, QSA positions/history, QSA tail/ties, PLE composition/history, and independent numeric oracles. Those tests are not evidence of an integrated unsharded model.

## Exact remaining blockers

The following composed operators are absent and are returned by `UnshardedModelRunner.missingOperators`:

1. `embeddingRepeatAndFP16ResidualInitialization`
2. `pleHashGatherAndFP16StateComposition`
3. `hcReadProjectionAndDownMix`
4. `gdnProjectionQKL2And16To48Expansion`
5. `gdnExpSoftplusBetaAndOutputProjection`
6. `qsaProjectionFP16KVAndSparseAttention`
7. `qsaIndexerCompositionAndFP16OutputGate`
8. `hcWriteProjectionAndInjection`
9. `mlpHCReadProjection`
10. `wholeExpertQ4GEMVAndOrderedMoEAccumulation`
11. `sharedExpertQ8GEMV`
12. `finalHCMixerAndLMHeadGEMV`

The existing Metal primitives use FP32 HC/PLE buffers and KV8 QSA kernels; they do not by themselves provide the requested FP16-state reference composition. Detailed layers 0-3 trace population, final-mixer/head execution, end-to-end logits, and generated tokens therefore remain unimplemented.

Also open and unclaimed: chunked prefill, the 32K parity gate, separate KV8 qualification, distributed execution, checkpoint parity, and real-source numerical diagnostics. The verified model source is not installed on node1 at the path below; it must be staged and verified before controller-approved execution.

## Future real-reference command (not run)

After controller review, operator completion, and verified source staging:

```sh
cd /Users/node1/Downloads/TTDD/project
TMPDIR=/Users/node1/Downloads/TTDD/tmp HOME=/Users/node1/Downloads/TTDD/home \
  .build/out/Products/Debug/ttdd reference \
  --source /Users/node1/Downloads/TTDD/models/qwen3.8-flash-next_125B_A6B_4E-8R-16N \
  --prompt "difference swift vs c++ in detail" \
  --trace /Users/node1/Downloads/TTDD/traces/unsharded-review.json
```

## Controller review remediation

- Geometry RED/GREEN logs: `/Users/node1/Downloads/TTDD/review-geometry-red.log` and `review-geometry-green.log`. The real-format repeating mask is `[2,2,2,1]`: `1=QSA`, `2=GDN`. Full vocabulary is `248320`; PLE EOS is `248044`.
- Trace RED/GREEN logs: `review-trace-red.log` and `review-trace-green.log`. Comparison now requires vocabulary `248320`, nonempty exact-length final logits, valid entry shape/value counts, and finite nonnegative tolerance before indexing; empty/missing/malformed traces throw.
- Trace-output RED/GREEN logs: `review-path-red.log` and `review-path-green.log`. Existing and absent outputs use canonical, component-wise symlink-safe containment; missing directories are created individually and existing outside files are untouched.
- Raw generation stopping must include both token IDs `248046` and `248044`. PLE EOS `248044` is not the complete stopping rule.
- Focused review verification: 12 tests, 0 failures (`/Users/node1/Downloads/TTDD/review-focused.log`).
- Final full verification: 121 tests, 0 failures, 2 existing diagnostics skipped, zero warnings (`/Users/node1/Downloads/TTDD/review-full.log`).
- `git diff --check`: exit 0. Remediation commit: `HEAD`; exact hash returned to the controller. No real model or other node was used; no push performed.
