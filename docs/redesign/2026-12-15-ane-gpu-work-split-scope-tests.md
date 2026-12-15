# ANE/GPU work-split scope tests — 2026-12-15

Owner direction: the target is not to hide an ANE pass behind the GPU, but to
offload GPU work to the ANE and increase aggregate prefill tok/s by splitting
the work in configurable ratios (for example 40:60, 50:50, 60:40). All three
scopes below are to be tested.

## Scope definitions

1. **Scope 1 — split currently ANE-eligible stages by token ratio.** Keep the
   existing compact t1 engines and split the HC MLP up/router work between the
   two devices: an ANE-share token group runs HC up/router on the ANE and the
   other group runs the same work on the GPU, concurrently. The GPU still runs
   the full MoE batch.
2. **Scope 2 — offload additional stages to the ANE.** Add ANE coverage for
   stages currently on the GPU. Existing full-M5 support covers HC attention-up
   and shared-expert gate/up; QSA/GDN projections and routed-expert gate/up have
   partition enums/exporters but are not wired through the runtime. All-layer
   artifacts and resident memory are open blockers.
3. **Scope 3 — whole-token assignment.** Assign whole tokens to ANE-assisted
   and GPU paths while respecting the per-stage placement rules. With only the
   current HC stage this is equivalent to Scope 1; it becomes distinct once
   Scope 2 adds more ANE stages.

## Scope 1 implementation

`TTDD_ANE_PREFILL_SHARE=N` (1...99) selects the ANE percentage of tokens for
the HC up/read-mix/router stage. The GPU HC-down runs for the whole batch, then
the first `gpuCount` tokens use the GPU HC-up path and the last `aneCount`
tokens use the compact ANE engine concurrently. The full-batch MoE follows.
The B=32 fused engine supports shares up to 50% for a 64-token batch; 60% needs
the B=64 engine.

Code: `DistributedBackend.executeGPUFusedHCGroup`,
`DistributedBatchExecutor.runGPUFusedHCSharePipeline`, env
`TTDD_ANE_PREFILL_SHARE`.

## Scope 1 paired results

Canonical 64-token ChatML prompt, greedy, second (warm) request; the identical
GPU configuration was run first and last. All output hashes matched
`773e45a84abbedeadcc5757eb6ee4e7a` on every arm and both requests.

| Arm (ANE share) | Round 1 ms | Round 2 ms | Paired Δ vs GPU (ms) |
| --- | ---: | ---: | ---: |
| GPU baseline | 4270.13 | 4271.53 | — |
| S40 (ANE 40%, B32) | 4158.55 | 4198.34 | −111.58, −73.19 |
| S50 (ANE 50%, B32) | 4312.99 | 4205.71 | +42.86, −65.82 |
| S60 (ANE 60%, B64) | 4478.48 | 4287.66 | +208.35, +16.13 |

The GPU baseline spread was 1.40 ms. S40 is the only ratio with a same-direction
improvement in both rounds (mean −92.4 ms, about −2.2%); S50 was inconsistent,
and S60 was slower (B64 padded ANE work). The first-request cold timings were
not improved: S40 ~6.01/5.88 s versus baseline ~5.34/5.46 s. Enabling
`TTDD_ANE_PREWARM=1` did not remove that cold gap (6.01 s first request, warm
4.16 s), so the cold regression needs its own explanation before claiming a
first-request win.

The tuning result is therefore only a warm-request Scope 1 gain. The remaining
prefill time is dominated by GPU-exempt stages that Scope 1 cannot move.

## Scope 1 default and placement note

This is an experimental work-split path. It deliberately runs the GPU HC-up
path for the GPU share even though HC-up/router is an ANE-required placement in
production; the existing fail-closed production path is unchanged and remains
ANE for every non-exempt stage. Scope 2 will test whether moving additional
stages to ANE can produce a larger, placement-compliant gain.

## Next tests

- Scope 2: build/test additional ANE stages. The current full-M5 runtime already
  has HC attention-up and shared-expert gate/up code paths; generating all-layer
  artifacts and running within the 8 GB node budget is the immediate task.
  QSA/GDN projections and routed-expert gate/up need new runtime wiring and are
  follow-ups.
- Scope 3: apply a common token partition across all ANE-eligible stages once
  Scope 2 provides more than one stage.
