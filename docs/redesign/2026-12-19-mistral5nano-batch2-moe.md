# Mistral 5 Nano — shared-sequence batch-2 local MoE

Date: 2026-12-19

## Implementation

`Mistral5NanoMoEFFNBatch2.local` batches the two-position portion of a MoE stage:

- Gate projection batch2 GEMV across two shortcut inputs (one gate-weight read)
- Down projection batch2 GEMV across two shortcut inputs (one down-weight read)
- Exact top-10 routing per position from the batched gate logits
- Routed-expert dispatch remains **per position** because expert sets differ
- Shared clamped FFN uses the batch2 dense-FFN implementation

## Verification and timing

Real MoE block weights (block 3, 512 experts, top-10); deterministic two inputs:

- `maxdiff = 0.0` for routed latents and shared hidden vectors
- Routing IDs/weights exactly equal to two independent single-token MoE locals
- Pair timing: **3.948 ms** for two single locals vs **3.241 ms** for batch2
  local — **1.22×** faster

The speedup is modest because routed-expert work is still two separate
dispatches; only gate/down/shared-expert weight traffic is reused.

## Not yet done

- Batch-2 routed-expert kernel using the union of the two top-10 expert sets
  (route overlap is only ~32%, so potential reuse is limited)
- Batch-2 GDP attention and sparse MQA
- Batch forward wiring and target/MTP verification with paired allreduce
