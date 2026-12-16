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

## Scope 2 first additional stage — shared-expert gate/up

The runtime's full-M5 shared path was enabled alongside the compact B32 HC
engine using a hybrid registry (`--ane-prefill models/ane-prefill-shared`,
`TTDD_ANE_HYBRID_PARTIAL=1`, `TTDD_ANE_HYBRID_COMPACT_HC=1`). All 48 layers'
`moeSharedGate`, `moeSharedGateProj` and `moeSharedUp` artifacts were generated
with `tools/package_ane_shared_all.py`; the batched ANE projection now chunks by
each partition's batch size (8). The existing full-M5 attention HC-up paths
remain GPU-only when their partitions are absent, while the compact B32 HC
engine is preferred over the full-M5 HC-MLP branch.

Paired S40 base versus S40 + shared offload:

| Arm | Cold ms | Warm ms | Warm Δ |
| --- | ---: | ---: | ---: |
| S40 base | 5551.06 | 4185.20 | — |
| S40 + shared ANE | 5657.21 | 4318.16 | +132.96 |

Both hashes matched `773e45a84abbedeadcc5757eb6ee4e7a`. Moving shared gate/up to
the ANE made prefill slower because the full-M5 shared path runs three
batch-8 ANE projections synchronously before the GPU SwiGLU/shared-down work.
It is useful evidence that all-token serial offload of an additional stage is
not automatically a win; a token-pipelined overlap of that stage is needed.
Other Scope 2 candidates (HC attention-up, QSA/GDN projections, routed
gate/up, HC/shared down) are still not tested/wired.

## Scope 3 status

With only the HC stage enabled, whole-token assignment is exactly the Scope 1
token partition; the S40/S50/S60 measurements above apply. A distinct Scope 3
test requires a common token partition across the additional Scope 2 stages,
which is the next implementation step.

## Scope 3 first whole-token test — HC + shared stages

`TTDD_ANE_WHOLE_TOKEN=1` uses the common token partition across the HC split
and the shared-expert stage: the GPU group runs GPU HC and GPU shared, while the
ANE group runs ANE HC and ANE shared. The routed MoE is consequently split by
the same partition (two GPU MoE groups); the result is a true whole-token
device assignment for the currently supported ANE stages.

| Arm | Cold ms | Warm ms | Warm vs S40 base |
| --- | ---: | ---: | ---: |
| Scope 1 S40 base | 5551.06 | 4185.20 | — |
| Scope 2 S40 + shared ANE all tokens | 5657.21 | 4318.16 | +132.96 |
| Scope 3 S40 whole-token (HC + shared) | 5755.14 | 5008.01 | +822.81 |

All hashes matched `773e45a84abbedeadcc5757eb6ee4e7a`. The whole-token result is
much slower: the ANE shared projections and the two-group MoE split cost more
than the saved GPU work.

## Current conclusion across the three scopes

All three scopes have now been exercised once with the shared-expert stage as
the first Scope 2 addition. Scope 1 S40 (ANE 40% / GPU 60% of the HC work) is
the only configuration that improved warm prefill (~2.2%); Scope 2 and Scope 3
were slower. This does not close the max-prefill question: Scope 2 still has
larger candidate stages (HC attention-up, QSA/GDN projections, routed gate/up,
HC/shared down), and the additional stages tested here were not overlapped
with GPU work. The next work is either to overlap an additional stage's ANE
work with GPU work or to wire/test the larger remaining Scope 2 stages.

## Scope 2 shared stage with overlap

The shared-expert gate/up ANE projections can run in a background task while
the main thread runs the GPU routed-Q4 MoE (`TTDD_ANE_OVERLAP_SHARED=1`); the
GPU shared-down follows after the ANE task joins. All hashes matched.

- Initial arm: OVL warm 4090.83 ms (S40 base 4185.20 ms).
- Mixed paired round: GPU 4186.51/4268.98 ms, OVL 4114.45/4218.93 ms
  (OVL lower in both rounds, mean -61 ms).
- Confirmation pair: GPU 4204.77/4180.06 ms, OVL 4414.36/4285.95 ms
  (OVL slower in both, mean +158 ms).

The baseline spread was 25-82 ms across these rounds, and the OVL effect
changed sign, so overlapping the shared ANE stage is **not a robust win**.
The earlier 4090 ms single arm was not reproducible. The shared stage is
too small relative to the ANE dispatch/contention cost; larger Stage 2
candidates are needed.

## Revised conclusion

Scope 1 S40 remains the best-supported candidate (initial paired rounds
-111.58/-73.19 ms; one later round was noisy and one S40 arm was +258 ms).
Scopes 2 and 3, using the shared-expert stage, are slower or not robust.
The max-prefill question remains open for the larger Scope 2 candidates:
HC attention-up, QSA/GDN projections, routed gate/up, HC/shared down. These
need another ANE artifact/runtime integration and should be tested with
overlap, not just synchronous offload.

## Cold-request handling (2026-12-16)

`DistributedModelRunner` previously turned on ANE prefill for the first request
immediately, even though the engine and its ANE page state were cold. The
token-share path now runs the first prefill on the GPU whenever
`TTDD_ANE_PREFILL_SHARE` selects a share, the fused batch engine is active, and
no full-M5 registry is installed. The warm flag lives on `DistributedBackend`
because `ServeCommand` constructs a new runner for each request; a runner-local
flag would make every request cold. Full-M5 registries are excluded so their
fail-closed ANE placement is unchanged.

Canonical 64-token ChatML prompt, prefill milliseconds in request order:

| Arm | Request 1 | Request 2 | Request 3 |
| --- | ---: | ---: | ---: |
| S40 fallback, run A | 5626.69 (`ane_pf=0`) | 4624.63 (`ane_pf=48`) | — |
| S40 fallback, run B | 5744.18 (`ane_pf=0`) | 4652.44 (`ane_pf=48`) | 4456.10 (`ane_pf=48`) |
| S30 fallback | 5802.70 (`ane_pf=0`) | 5003.21 (`ane_pf=48`) | 4469.23 (`ane_pf=48`) |
| S40 fallback + startup ANE prewarm | 5632.06 (`ane_pf=0`) | 4551.41 (`ane_pf=48`) | 4585.80 (`ane_pf=48`) |
| GPU baseline | 5322.72 | 4432.02 | 4925.68 |

The first request now follows the GPU path and carries no cold ANE stage. The
warm S40 requests are still around 4.45–4.65 s; the earlier ~2.2% paired warm
gain is not robust in these runs. Startup prewarm did not produce a clear warm
win. S30 (larger GPU share, ANE 30% / GPU 70%) also did not improve on S40.

## Larger stage: batched HC attention-up

`hcReadAndGDNBatch` used to fall back to per-token `hcReadAndGDN` for every GDN
layer that had an ANE `hcAttnUp` partition, which discarded the batched GDN
projections. It now keeps the batch: GPU grouped norm/down/SiLU, batched
`aneHCUpBatch`, GPU read-mix, then the existing batched GDN. Only `B == 1`
still uses the per-token path. The 4-layer `ane-prefill-hcattn4` artifacts
(layers 0, 1, 2, 4; batch 8) are exercised through this path.

The H4 arm used S40 plus that registry with `TTDD_ANE_HYBRID_PARTIAL=1`,
`TTDD_ANE_HYBRID_COMPACT_HC=1`, and `TTDD_ANE_SHARED_OFFLOAD=0`; the hcAttn-only
registry has no shared partitions, so without the last setting the full-M5
shared path fails closed. Its generated reasoning tokens matched the GPU
baseline exactly (`sha256` prefix `313f671a59c452e4`). Prefill milliseconds:
**13153.27** first request, then **5674.23** and **5415.04**; all three report
`ane_pf=48`. The registry keeps the cold-request GPU fallback disabled. H4 is
about 0.96 s slower warm than the S40 fallback arm, so adding more HC
attention-up layers is not justified; the batch composition is retained for
correctness/full-M5 work, not as a prefill win.

The remaining larger Scope 2 candidates are QSA/GDN projections, routed gate/up
and HC/shared down; each still needs artifact/runtime integration and an overlap
design. The cold-request ANE term is removed for the S40 path, but the
max-prefill objective remains open.

## Paired S40 re-check after cold fallback (2026-12-16)

The earlier S40 warm gain was measured before the cold-request policy. A fresh
interleaved run on the installed service (three requests per arm, warm value =
third request, alternating order) was run to re-derive the effect:

| Pair | Arm order | GPU warm ms | S40 warm ms | Δ S40 − GPU |
| --- | --- | ---: | ---: | ---: |
| 1 | GPU, S40 | 4212.52 | 4528.01 | +315.49 |
| 2 | S40, GPU | 4366.12 | 5243.12 | +877.00 |
| 3 | GPU, S40 | 4604.45 | 4688.50 | +84.05 |

GPU mean 4394.36 ms; S40 mean 4819.88 ms; mean paired Δ **+425.51 ms**
(S40 slower). All 18 responses (six arms × three requests) had the same
generated reasoning hash (`313f671a59c452e4`), so the output was invariant.
The GPU warm spread was 392 ms, and the +877 ms S40 pair is an outlier, but S40
lost all three pairs, including the smallest at +84 ms. The first-request GPU
fallback behavior is unchanged and correct; the earlier ~2.2% warm gain is not
reproduced on this build. S40 is not currently a supported prefill win.

### No-fallback control

To separate the cold-request policy from S40 itself, the same three-pair check
was repeated with `TTDD_ANE_COLD_GPU_FIRST=0` so the first request ran the S40
ANE path too. Warm value is the third request:

| Pair | GPU warm ms | S40 no-fallback warm ms | Δ S40 − GPU |
| --- | ---: | ---: | ---: |
| 1 | 4388.88 | 4627.89 | +239.01 |
| 2 | 4629.17 | 4444.14 | −185.03 |
| 3 | 4311.50 | 4695.08 | +383.58 |

Means: GPU 4443.18 ms, S40 no-fallback 4589.04 ms; mean paired Δ **+145.85 ms**
(S40 slower), with the direction reversing in one pair. All 18 responses again
matched generated hash `313f671a59c452e4`. Removing the cold-request fallback
therefore does not recover a supported S40 win; the earlier ~2.2% gain remains
unreproduced. The cold policy itself may add warm cost by leaving the ANE engine
unwarmed, but this was not a paired comparison and does not change the
conclusion that S40 is not a current prefill win.
