# Node1 distributed backend review-blocker report

Date: 2026-11-30

## Status

The reviewed backend from `0ee2a903` was restored onto current `main` as local cherry-pick `70907b3b`, then its placement, cache-transaction, QSA-indexer, checkpoint, and PLE-review blockers were addressed. This is a local correctness implementation, not a production-ready, model-correctness, throughput, or distributed-capability claim. No push, model access, other-node operation, MacBook edit, publication, or subagent was used.

## Implemented

- Q8 loading now collects the complete requested logical range from real packer 16-row placements, sorts by logical offset, rejects gaps/overruns/shape mismatches, reads each payload into one contiguous Metal buffer, and caches the assembled range. The test uses actual `V3Packer.pack` output: 192 ordered placements assemble the rank-0 3,072-row QSA query projection and match an independent Q8 projection.
- Expert NVMe reads now complete in staging buffers before live cache bytes change. Overwritten slots retain rollback bytes until the entire distributed layer succeeds. Cache metadata and byte rollback cover short reads, eviction, routed-stage failure, and later failures through the final HC write; retry reloads rather than accepting stale hits.
- QSA stores finalized FP16 pooled indexer blocks separately from the bounded current four-row raw block. The new Metal pooled-score path handles a ragged current block and retains fixed lower-index tie-breaking. Checkpoints cover both the next pooled row and next ragged raw row, in addition to KV8 state.
- Distributed PLE uses Metal Q8 projections followed by the reference's explicit fixed-FP16 normalization, signed-square-root gate, dilated convolution, and ordered residual additions. Nine-row history append and rollback use the same state container. Two chained steps match an independent fixed-FP16 oracle exactly.
- Restored test fixtures use canonical contained temporary directories instead of the invalid hard-coded `/Users/node1` path on the current host.

## Test evidence

Focused command:

```sh
swift test --filter 'DistributedBackend|DistributedLayerExecutorTests|QSAKernelTests|PLEKernelTests|DenseShardTests/testDistributedBackendLoadsCompleteOrderedRealPackerQ8RowSequence'
```

Result: exit 0; 23 RuntimeTests, one real-packer PackerTests case, and nine MetalBackendTests passed. Log contained no `warning:` or `error:` diagnostics.

Full command:

```sh
swift test
```

Result: exit 0; **206 tests passed, zero failures**, with four explicitly opt-in benchmark tests skipped. Per target: Transport 3, Runtime 91, Packer 52 (two skipped), Package 22, MetalBackend 25 (two skipped), Core 13. The final untimed run took 2,724.548 seconds because the existing debug CPU reference cases perform many full 48-layer forwards. The complete log contained no `warning:`, `error:`, `failed`, or `FAIL` diagnostics. An earlier run hit the 15-minute harness timeout without a test failure and was superseded by this complete run.

Logs are temporary verification artifacts under `/tmp`, not repository deliverables.

All operator fixtures with synthetic tensors remain synthetic tests, even when they execute real Metal kernels or loopback TCP collectives. The real-packer test starts from a synthetic SSDAI fixture but exercises actual `V3Packer` output; it is not a real-model layer gate.

## Exact remaining gates

1. **Node distribution:** no packages were copied to or run on other nodes. The four-node maintenance/distribution gate remains open.
2. **TTDD unsharded 32K reference parity:** the explicit 24 GB MacBook Task 3 gate remains open, including frozen FP16-state outputs and discrete decisions at 32K and separate KV8 qualification. No MacBook work was performed.
3. **Real one-layer Task 5 gate:** run one real GDN layer and one real QSA layer from verified packages on the healthy four-node ring; compare intermediate tensors, router top-10 margins/ties, QSA selections, and outputs against Task 3 across varied seeds and cache states. Measure slowest-node loaded-layer GPU/SSD/ring/idle time and validate the 48-layer projection before stacking layers.
4. **Full Task 6 execution:** compose and validate all 48 layers, distributed chunked prefill and decode handoff, on-demand embedding/LM head/sampling/stopping, cancellation and full-state checkpoint/restore, 32K sessions, and per-node memory/zero-swap gates.
5. **Performance qualification:** fixed-FP16 distributed PLE currently performs its non-projection transition on CPU for reference correctness. It has no production performance qualification; any future fused-Metal replacement must repeat the independent multi-step exact-parity and rollback tests.
