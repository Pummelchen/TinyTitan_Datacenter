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


## Composed-operator continuation

### Status

**IMPLEMENTED for the synthetic unsharded reference scope.** Building on reviewed `8d72f9be`, all twelve previously listed composed operators are implemented and `UnshardedModelRunner.missingOperators` is empty. `forward` now performs embedding/repeat, layer-1 PLE, all 48 GDN/QSA layers with both HC transitions, normalized top-10 routing, ordered whole-expert Q4 MoE, sigmoid-gated shared Q8 MoE, the final HC mixer, on-demand LM-head GEMV, and stable greedy argmax. It requires a weight provider and sequential positions; absent weights fail before mutation. No real model was executed and no real-model numerical parity is claimed.

Commit: `HEAD` containing this continuation report; the exact hash is returned to the controller. No push was performed.

### Implemented continuation files

- `Sources/Runtime/UnshardedModelRunner.swift`: complete synchronous 48-layer composition, detailed traces, final head, and sequential input checks.
- `Sources/Runtime/UnshardedOperators.swift`: grouped HC norm/read/write composition and shared operator result types.
- `Sources/Runtime/UnshardedGDNOperator.swift`: FP16 projection-stage rounding, causal conv, exact q/k RMS/delta scales, 16-to-48 grouped expansion, FP32 recurrence, `exp(A_log)`/softplus/beta, per-head scaled norm, sigmoid gate, and output projection wiring.
- `Sources/Runtime/UnshardedQSAOperator.swift`: weighted norm/NeoX RoPE, FP16 KV append/history, raw/pooled indexer scoring, exact tail/tie selection, sparse softmax attention, and sigmoid output gate.
- `Sources/Runtime/UnshardedPLEOperator.swift`: corrected signed-root gating, grouped norms, unnormalized value addition, SiLU dilated convolution, nine-row normalized history, and FP16 residual composition.
- `Sources/Runtime/UnshardedMoEOperator.swift`: raw whole-expert group-64 Q4 decode, SwiGLU, down projection, and route-weighted output.
- `Sources/Runtime/UnshardedWeightProviding.swift`: streaming-weight interface used by the real SSDAI store and the non-materializing full-stack synthetic driver.
- `Sources/Runtime/UnshardedWeightStore.swift`: numeric Q8 GEMV and source FP16 PLE row gather with wrapping hash arithmetic and latching EOS history; embedding/LM-head reads remain on demand and routed experts remain uncached.
- `Sources/Packer/SSDAIModelTypes.swift`, `Sources/Packer/SSDAIReader.swift`: decode and validate the source PLE hash fields needed by the gather.
- `Sources/Runtime/ReferenceTrace.swift`: optional token position in entry identity/comparison, preventing collisions across sequential forwards while retaining compatibility with entries lacking a position.
- `Sources/Runtime/UnshardedSessionState.swift`: sequential next-position tracking; reviewed geometry, allocation, and containment remain unchanged.
- `Tests/RuntimeTests/UnshardedComposedOperatorTests.swift`: independent HC/GDN/QSA/PLE/Q4 oracles, QSA boundary/ties, and five-position full 48-layer trace/final-head integration.
- `Tests/PackerTests/UnshardedWeightStoreTests.swift`: real-format Q8 GEMV arithmetic and PLE hash/EOS/FP16 gather coverage.
- `Tests/RuntimeTests/UnshardedRunnerOptionsTests.swift`: missing-weight fail-closed behavior replaces the obsolete blocked-forward assertion.

### TDD evidence

- Initial composed RED: `/Users/node1/Downloads/TTDD/unsharded-composed-red.log` failed because the provider, gather, and composed APIs were absent.
- Real-format PLE RED: `/Users/node1/Downloads/TTDD/unsharded-ple-red.log` captured the absent gather path before implementation.
- First complete execution: `unsharded-composed-green-3.log`. GDN, HC, and Q4 passed; two new QSA expectations were wrong. The trace expectation was corrected to all five visible selections, and the attention oracle now independently accounts for RoPE-dependent historical scores. Production rounding or selection was not changed to fit those incorrect expectations.
- Corrected composed GREEN: `unsharded-composed-green-5.log`: 6 composed tests plus 1 real-format PLE test, 0 failures.
- Additional direct nonzero PLE and store-backed Q8 GREEN: `unsharded-store-ple-green.log`: 3 tests, 0 failures.
- Final review: author self-review because subagents were explicitly prohibited. Tensor names and semantics were checked against TT `Qwen38FlashFamily`, `PLEHash`, `HyperConnection`, GDN, and QSA indexer source. No critical or important finding remained.

### Final verification

All commands ran on node1 in `/Users/node1/Downloads/TTDD/project` with `TMPDIR=/Users/node1/Downloads/TTDD/tmp` and `HOME=/Users/node1/Downloads/TTDD/home`.

- `swift test --no-parallel --filter Unsharded`: **26 tests, 0 failures**. Log: `/Users/node1/Downloads/TTDD/unsharded-focused-final.log`.
- `swift test --no-parallel`: **128 tests, 0 failures, 2 existing opt-in model diagnostics skipped**. Log: `/Users/node1/Downloads/TTDD/unsharded-full-final-2.log`.
- Both final logs contain **zero `warning:` diagnostics and zero error diagnostics**. The full command exited 0.
- `git diff --check`: exit 0.
- No real model execution, other-node access, package repack, MacBook retained edit, or push occurred.

### Remaining concerns and unclaimed gates

This is an intentionally synchronous reference implementation, not a performance path. Synthetic coverage is not checkpoint parity. Chunked prefill, the real one-layer/32K parity gates, separate KV8 qualification, checkpoint restore parity, and distributed execution remain open and unclaimed. The verified real model source must be staged and verified before controller-approved execution.

The future real-reference command is unchanged from the section above and was **not run**.


## Independent-review remediation: TT FP16 and transactional forward

### Status

**REMEDIATED for the synthetic fixed-FP16 reference scope.** The three high-severity findings against `a9417c05` were reproduced and addressed. The runner now follows TT's FP16 activation boundaries, uses typed FP16 convolution/PLE/indexer state, and rolls back the complete session and trace after any forward error. No real model was executed and no checkpoint parity is claimed.

Commit: `HEAD` containing this remediation report; the exact hash is returned to the controller. No push was performed.

### FP16 corrections

TT source inspection covered `HyperConnection`, `PLEBlock`, GDN and QSA kernels, `utility.metal`, `rmsnorm.metal`, and MoE down-reduce kernels. The implementation now rounds:

- Q8 inputs and outputs, embedding/HC/PLE/GDN/QSA projections, HC grouped norms, SiLU low-rank state, read gates/read output, and write gates.
- GDN raw QKV/gates, causal-convolution output and FP16 tail state, existing q/k/readout/gated boundaries, while keeping recurrence FP32.
- QSA input projections, raw indexer keys, pooled means, norm/RoPE outputs, and attention output; raw and pooled indexer arrays are now typed `Float16`.
- PLE key/value, grouped norms, score, signed-root gate, gated value, normalized history, SiLU convolution, and two separate residual additions; history is typed `Float16`.
- Shared INT8 gate/up and routed/shared SwiGLU activations, normalized stored route weights, combined routed/shared output, and final routed sum. Routed Q4 gate/up remain FP32 through the fused activation; individual Q4 down values and routed accumulation remain FP32 until the final FP16 sum.

`UnshardedSessionState` retains FP32 GDN recurrence but uses FP16 convolution tails, PLE history, and QSA raw/pooled indexer history. `UnshardedModelRunner` enforces provider-independent FP16 projection boundaries; the real store also rounds direct Q8 GEMV inputs/outputs.

### Transactional correction

`forward` checkpoints residual, PLE history/tokens, every instantiated GDN recurrence/convolution state, every QSA KV/raw/pooled/finalized state, next position, and the trace. Any thrown error restores all of them before rethrowing. The injected failure occurs at layer-3 `self_attn.o_proj`, after earlier residual/PLE/GDN mutation and the current QSA cache append. The test proves pristine-state/trace restoration and exact output/state/trace equality between a successful retry and an untouched clean run.

### Validation strengthening

- The nonzero 48-layer fixture uses distinct nonzero GDN/QSA output and shared-down wiring, nonzero PLE/GDN/QSA intermediates, and independently hand-computed FP16 residual/final-mixer/head values. It proves final logits for distinct rows and greedy output token `7`, and checks exact tensor names across first/last and GDN/QSA layers.
- GDN recurrence oracles now exercise value heads `0`, `1`, `3`, and `47`, including key heads `1` and `15`, rather than sharing only key head zero.
- Composed sparse selection covers dense `2051`, boundary `2052` (including its partial boundary block), tied `2055`, and distinct-score `2055` cases.
- Existing HC/PLE/Q4/shared oracles now independently include the observed FP16 gates, activations, and residual additions. The real-format weight-store test requires exact `Float16` Q8 output.
- The old zero fixture remains as structural coverage, with its route expectation corrected to the TT FP16 stored weight.

### RED/GREEN evidence

- `/Users/node1/Downloads/TTDD/review-fp16-transaction-red.log`: intended RED, missing state snapshot and FP16 state API.
- `review-fp16-operators-green-1.log` through `-4.log`: compilation/oracle corrections isolated test-input mistakes; no semantic tolerance was loosened. `-5.log` is GREEN: 12 Runtime plus 2 Packer tests, 0 failures.
- `review-transaction-nonzero-green-1.log`: rollback/retry passed. The nonzero test initially queried intentionally absent detailed trace entries for layers 4–47; only the test range was corrected to documented detailed layers 0–3.
- `review-nonzero-green-2.log`: nonzero full-stack residual/head/argmax test passed.
- `review-math-green.log` and `-2.log`: old FP32 weight/output expectations failed as intended after TT FP16 routing/addition. `review-math-green-3.log`: 5 tests, 0 failures.

### Final verification

On node1 with the same contained `TMPDIR` and `HOME`:

- `swift test --no-parallel --filter Unsharded`: **28 tests, 0 failures**. Log: `/Users/node1/Downloads/TTDD/review-focused-final.log`.
- `swift test --no-parallel`: **130 tests, 0 failures, 2 existing opt-in model diagnostics skipped**. Log: `/Users/node1/Downloads/TTDD/review-full-final.log`.
- Both logs contain zero warning, error, or failure diagnostics. The local SSH wrapper reached its 900-second limit after the focused pass, but the original remote full-suite process continued, exited, and recorded every target passing; no duplicate suite was started.
- `git diff --check`: exit 0. Final review was author self-review because subagents were explicitly prohibited.
- No real model, other node, push, package repack, or MacBook retained edit occurred.

### Remaining concerns

Synthetic fixed-FP16 tests are still not real-model parity. Chunked prefill, real one-layer/32K gates, KV8 qualification, checkpoint parity, and distributed execution remain open and unclaimed. The future real-reference command above remains unrun.


## Routed Q4 activation-boundary correction

**FIXED.** Re-review of `491ebd73` correctly distinguished fused routed Q4 from shared INT8: TT keeps routed `gateAcc` and `upAcc` FP32 through `SiLU(gate) * up`, rounding only the combined activation to FP16. The production change is limited to the two routed gate/up `roundOutput` flags. Shared INT8 retains its separate FP16 gate/up projections.

The independent test uses BF16 scale `0.51` and FP16 input `0.04`. Exact gate/up produce FP16 activation `0.0002117156982421875`; extra input rounding produces `0.00021183490753173828`. It verifies the FP32 down/route result directly, leaving final routed-sum rounding in the runner.

- RED: `/Users/node1/Downloads/TTDD/review-routed-q4-red.log`: actual `0.0006355047`, expected `0.0006351471` after proving the activation distinction.
- GREEN: `/Users/node1/Downloads/TTDD/review-routed-q4-green.log`: 7 routed/shared/math tests, 0 failures.
- Focused final: `review-routed-focused-final.log`: **29 tests, 0 failures**.
- Full final: `review-routed-full-final.log`: **131 tests, 0 failures, 2 existing opt-in diagnostics skipped**.
- Combined command exit 0; both logs contain zero warning, error, or failure diagnostics. `git diff --check` exit 0.
- The earlier blanket MoE wording above is corrected to state routed Q4 gate/up FP32 explicitly. No prefill work, real model, other node, push, or MacBook edit occurred.

Commit: `HEAD` containing this correction; exact hash returned to the controller.

## Source-independent chunked prefill

### Status

**IMPLEMENTED as an unoptimized sequential-operator correctness scaffold on reviewed `5c196f4f`.** `prefill(tokens:chunkSize:state:trace:)` returns ordered per-token results, supports fresh and continuation state, and is independent of scheduling chunk size. It takes one whole-request state/trace checkpoint and invokes the internal nontransactional forward for each token; public `forward` retains its own transactional rollback. No batched GEMM, expert-union scheduling, optimized prefill, real-model execution, or model parity is claimed.

Commit: `HEAD` containing this report; the exact hash is returned to the controller. No push was performed.

### Implemented files

- `Sources/Runtime/UnshardedModelRunner.swift`: ordered chunked-loop prefill, upfront empty/chunk/token/32768-capacity validation, one whole-prefill rollback checkpoint, shared internal forward, and overflow-decode rejection before mutation.
- `Sources/Runtime/ReferenceTrace.swift`: hash-indexed duplicate detection, Codable-compatible full/bounded retention policy, selected-position full details, and discrete-only routes/QSA selections/PLE row metadata elsewhere. Existing short-test full traces and layers 0–3 detail behavior remain the default.
- `Sources/Runtime/ReferenceCommandOptions.swift`: positive `--chunk-size`, `--trace-mode full|bounded`, and nonnegative `--trace-positions`; canonical symlink-safe output containment is unchanged.
- `Sources/CLI/main.swift`: reference input now uses prefill and the selected trace policy.
- `Tests/RuntimeTests/UnshardedPrefillTests.swift`: fresh/ragged and continuation equivalence, subsequent decode, FP16/FP32 bit patterns, discrete choices, second-requested-token late failure, exact successful retry, validation immutability, direct 32767/32768 boundaries, bounded retention/Codable, and 2000-entry duplicate indexing.
- `Tests/RuntimeTests/UnshardedRunnerOptionsTests.swift`: chunk/trace CLI controls and rejection cases.

### RED/GREEN evidence

- RED: `/Users/node1/Downloads/TTDD/prefill-red.log` failed compilation because prefill, capacity errors, and bounded retention were absent.
- Initial focused execution: `/Users/node1/Downloads/TTDD/prefill-green-3.log` passed all 7 prefill tests in 1654.496 seconds. Its only failure was a test assertion comparing canonical `/private/var` output against noncanonical `/var`; production containment was not implicated. The assertion was corrected to the existing canonical-path helper.
- Final focused GREEN: `/Users/node1/Downloads/TTDD/prefill-focused-final.log`: **5 tests, 0 failures**, including the strengthened failure on the second requested token and all four CLI option tests. Zero warning or error diagnostics.
- Direct CLI containment check: `/Users/node1/Downloads/TTDD/prefill-cli-reject.log` reports `traceOutsideTTDD` before reading the nonexistent source.
- Full final GREEN: `/Users/node1/Downloads/TTDD/prefill-full-final.log`: **139 tests, 0 failures, 2 existing opt-in real-model diagnostics skipped**; exit 0 and zero warning/error diagnostics. `git diff --check` exit 0.

### Concerns and unclaimed gates

This scaffold deliberately schedules the existing sequential operator path; chunking provides transaction/API semantics, not speedup. Bounded traces retain discrete metadata for every position, so they remain linear in context length while avoiding unselected floating-point payloads. Ordered per-token results still include each full final-logit vector by API contract. Synthetic exact equivalence is not real-model parity. The real one-layer/32K gates, KV8 qualification, checkpoint parity, distributed execution, and optimized batched prefill remain open and unclaimed. No real model, other node, MacBook edit, package repack, subagent, or push occurred.

## Prefill resource-bound remediation

### Status

**FIXED on reviewed `c3806d08`.** Prefill now streams each `UnshardedForwardResult` to an optional throwing consumer and returns only `[Int]` output tokens. The CLI supplies no consumer and never accumulates full per-token logits. The consumer runs in token order inside the existing whole-request transaction; sequential state/trace behavior is unchanged. Trace bounded mode now has hard entry, estimated-byte, route/QSA-selection, and selected-position limits and fails closed before mutation when any limit would be exceeded.

Commit: `HEAD` containing this report; exact hash returned to the controller. No push was performed.

### Resource arithmetic and policy

- Previous full-logit accumulation at 32768 tokens: `32768 * 248320 * 4 = 32,547,799,040 bytes = 30.3125 GiB`, excluding array/struct overhead.
- New returned output-token storage: `32768 * 8 = 262,144 bytes = 0.00024414 GiB`. Each full-logit result is released after its consumer call unless that caller deliberately retains it; the CLI retains none.
- Default bounded trace limits: 4096 entries, 64 MiB estimated stored payload/metadata bytes, 65536 route/QSA selections, and four selected positions. All four are configurable through CLI flags. Entry-byte accounting includes stored Float values, routes, QSA selections, shape/name/fixed metadata, and the single current final-logit vector; the entry cap also bounds index/dictionary growth.
- There is no silent truncation. An over-budget append or final-logit update throws and leaves the trace unchanged; prefill therefore restores its whole initial state/trace checkpoint. Full mode remains available for short reference tests.

### Implemented files

- `Sources/Runtime/UnshardedModelRunner.swift`: incremental result consumer and output-token-only return, with no full-result array.
- `Sources/Runtime/ReferenceTrace.swift`: `TraceLimits`, `Usage`, fail-closed pre-append accounting, selected-position limits, final-logit replacement accounting, decode-time policy/usage validation, and bounded Codable policy limits.
- `Sources/Runtime/ReferenceCommandOptions.swift`: `--trace-max-entries`, `--trace-max-bytes`, `--trace-max-selections`, and `--trace-max-selected-positions`, with bounded-mode validation and unchanged output containment.
- `Tests/RuntimeTests/UnshardedPrefillTests.swift`: bounded streaming equivalence sink, output-token-only API, and synthetic 32768-position entry-budget test plus byte/selection/selected-position fail-closed checks.
- `Tests/RuntimeTests/UnshardedRunnerOptionsTests.swift`: explicit CLI budget parsing and invalid/full-mode/selected-count rejection.

### RED/GREEN evidence

- RED: `/Users/node1/Downloads/TTDD/prefill-resource-red.log`: missing streaming result API, `TraceLimits`, and trace-budget options.
- Initial implementation compile required only explicit `self` in the XCTest consumer closures; no production semantic change followed.
- Resource GREEN: `/Users/node1/Downloads/TTDD/prefill-resource-green-2.log`: **4 tests, 0 failures**, zero warnings/errors. The synthetic 32768-position stream stopped at exactly 64 entries/128 selections; byte and selection overflow left content and usage unchanged.
- CLI containment: `/Users/node1/Downloads/TTDD/prefill-resource-cli-reject.log` reports `traceOutsideTTDD` with all budget flags before nonexistent-source access.
- Focused final GREEN: `/Users/node1/Downloads/TTDD/prefill-resource-focused-final.log`: **13 tests, 0 failures**, including all nine prefill tests and four CLI option tests; zero warning/error diagnostics.
- Full final GREEN: `/Users/node1/Downloads/TTDD/prefill-resource-full-final.log`: **141 tests, 0 failures, 2 existing opt-in real-model diagnostics skipped**; exit 0 with zero warning/error diagnostics. `git diff --check` exit 0.

### Concerns

The runner remains an unoptimized sequential correctness scaffold. Byte usage is deterministic policy accounting rather than a claim about allocator RSS; entry count separately bounds overhead-bearing objects. Full mode is intentionally unbounded and must not be selected for untrusted long runs. Synthetic bounds and exact streaming equivalence are not real-model parity. No real model, other node, MacBook edit, subagent, or push occurred.
