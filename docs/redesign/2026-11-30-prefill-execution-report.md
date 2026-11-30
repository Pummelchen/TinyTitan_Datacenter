# Prefill execution integration report

## Scope and base

- Node: node2 only; project: `/Users/node2/Downloads/TTDD/project`.
- Base after the requested pull/rebase: `fe06b801991fd4e052770a3fc8287f53310a922f` (`origin/main`).
- No shared source interface was changed. `UnshardedModelRunner`, `ReferenceTrace`, MetalBackend, CLI, models, and the MacBook checkout were not modified.
- No model files were accessed, no distributed run was started, and no publication/push was performed.

## Exact optimization

`PrefillExecution` adds an opt-in Runtime adapter around the reviewed `MetalOps.encodeInlineQ8GEMM` and `MetalOps.encodeSlicedQ4ExpertBatch` operators.

- Inputs are rounded to FP16 before either path. Q8 outputs are FP16-rounded at the same projection boundary as `UnshardedModelRunner.project`; Q4 routed totals are FP16-rounded at the same boundary as the reference MoE path.
- Q4 packs whole raw expert tensors into the reviewed interleaved gate/up and down slab layout, builds one unique-expert union per chunk, and preserves per-token route order and routing weights.
- Work is chunked with a caller-selected positive maximum (128 tokens by default), including ragged tails. Metal scratch allocations are proportional to the current chunk, not the whole request.
- Every Metal chunk is compared bit-for-bit with the supplied sequential oracle after the required FP16 rounding. A matching chunk uses the Metal result; unavailable Metal, unsupported 128/192-channel slicing, malformed tensors, command/encoding errors, or any divergence explicitly select the sequential result.
- Invalid shapes, route counts, negative/overflowing expert IDs, and arithmetic-size overflow are rejected before oracle execution. Malformed Q4 tensor storage is rejected or falls back instead of reaching an unchecked `Data` subrange.
- Outputs are accumulated privately and the optional consumer is called once only after every chunk succeeds. An oracle failure returns no partial output and does not invoke the consumer. Existing `UnshardedModelRunner.prefill` state/trace snapshot-and-restore behavior remains unchanged.
- Fallback diagnostics retain at most 16 reasons and count omitted reasons separately; result cardinality remains exactly one vector per input token.

## Verification evidence

TDD evidence:

- Initial RED: compilation failed because `PrefillExecution` and `PrefillExecutionError` did not exist.
- Q4 packing RED: the real-Metal test trapped in `Data.replaceSubrange`; LLDB identified the failing Foundation call. Root cause was replacement past the row end instead of appending interleaved 36-byte tiles.
- Safety REDs: malformed Q4 weights trapped, negative expert IDs reached the oracle, and overflowing Q8 dimensions lacked checked-size handling.
- Final focused command: `swift test --filter PrefillExecutionTests` — 12 tests passed, zero failures and zero build warnings.
- Full debug run: `swift test` built warning-free and completed `RuntimeTests.xctest` with 71/71 passing. The local tool timeout later terminated the command during Packer tests, so this partial cross-bundle run is not claimed as a full-suite pass.
- Complete run: `swift test -c release` exited 0 with all six bundles passing: 184 tests, zero failures, zero warnings, and four existing skips (two PackerTests and two MetalBackendTests). RuntimeTests passed 71/71 in 36.547 seconds in this configuration.
- Full logs remain in ignored `.build/prefill-full-test.log` and `.build/prefill-full-release-test.log` on node2.

The focused tests execute real Metal on node2 for ragged Q8 chunks and Q4 expert-union chunks. They also cover exact Q8/Q4 divergence fallback, no-Metal and unsupported-channel fallback, bounded diagnostics, invalid requests, malformed tensors, overflow, and all-or-nothing result delivery.

## Remaining gates

- This workstream does **not** restructure `UnshardedModelRunner.performForward` into a 48-layer batched execution graph. Existing sequential prefill remains the default correctness path; the new executor is the opt-in operator integration boundary.
- The reviewed Q4 expert-union API accepts 128/192-channel slices. The current unsharded whole expert has 640 intermediate channels, so whole-expert Q4 uses the sequential fallback until an approved slicing adapter is available.
- Oracle comparison deliberately prioritizes correctness over speed and is not a TTFT/performance claim. No paired end-to-end prefill benchmark was run.
- No real-model 32K parity, TTDD unsharded 32K gate, real one-layer gate, distributed 48-layer execution, or node-distribution claim is added.
