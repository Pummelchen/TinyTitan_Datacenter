# ANE lookahead prefetch — research proposal (2026-12-16)

**Status: proposal. Nothing here is implemented or measured yet.** The
proposal reuses figures already recorded in other documents; every predicted
gain below is an estimate that has to be confirmed by the Phase 0 measurement
before any ANE code is written.

## 1. Why every ANE attempt so far lost

Each of these approaches put the ANE **on the critical path, doing work the GPU already does
cheaply**:

| Attempt | Result | Root cause |
|---|---|---|
| HC-only prefill split, terms-2 / t1 / fused | 1.91×, +7.5%, ±0% | GPU HC is ~4.5% of warm prefill; ANE prediction latency plus copies exceed it |
| Token-share S40 | −2.2%, then +426/+146 ms on re-check | Same ceiling; noise is larger than the effect |
| Two-group token pipeline | +6–10% | Splitting the MoE repeats expert loads and loses batch efficiency |
| Shared-expert offload (serial and overlapped) | +133/+158 ms | Three models per layer; dispatch floor ≈0.19 ms/model |
| Decode shared-expert overlap | +0.06 ms/layer in 3/3 pairs | GPU already hides the shared stage in its combined CB |
| Dense QSA/GDN decode projections | 1.07/1.57 ms vs 0.41/0.84 ms on GPU | Batch-1 dispatch-bound |
| Routed hot experts | Not viable | Top-8 covers 12% of routing; ANE 0.37–0.41 ms vs GPU 0.27 ms |

There are three structural reasons:

1. **Compute is not the bottleneck.** Decode is about 93 ms/token, made of
   58.5 ms GPU time (bandwidth- and dispatch-bound GEMV), about 14–16 ms of
   unhidden NVMe demand misses, about 17 ms of 96 ring collectives, and host gaps.
   Prefill DCS bandwidth is 7.5–8.5 GB/s, far below 100 GB/s. The ANE's large-batch
   FP16 FLOPs advantage has nothing to act on.
2. **Batch-1 ANE dispatch costs about 0.04–0.2 ms per model**, the same order as
   the GPU kernel it would replace. Synchronous replacement cannot win.
3. **ANE FP16 accumulation fails the frozen tolerances** of composed
   GDN/QSA/router stages, so the parity gates confine it to a few stages.

## 2. Reframing: use the ANE to predict, not to compute

The one input in TTDD where an approximate FP16 answer costs no correctness at all
is a **routing prediction used only to schedule expert I/O**. A wrong
prediction wastes a read; the real routing is still computed exactly on the GPU,
so the output SHA cannot change. That removes problem 3 entirely. Running the
predictor asynchronously, alongside rather than before the GPU, removes problem
2. Feeding it into expert I/O addresses problem 1, because expert I/O is the
largest non-GPU cost in both phases.

### 2.1 Prefill: expert loads are synchronous, with no cross-layer prefetch

`DistributedBatchExecutor.runMoEGroup` (`Sources/Runtime/DistributedBatchExecutor.swift`)
currently does this for each layer:

```text
attention(L) → all-reduce → HC write + router(L) → reserve
→ loadExpertSlices(misses)   ← synchronous NVMe, line 232
→ routedQ4BatchPartial(L) → all-reduce → next layer
```

`recordAndPredictNext(..., maxPrefetch: 0)` at line 270 means **nothing is
prefetched during prefill**. A 64-token batch touches about 271 unique experts
per layer (layer 0, routed hot-expert study), so roughly 150+ demand misses per layer
run serially with the GPU. The token-pipeline profile shows about 76 ms of
"MoE" per layer for a 32-token group, against about 87 ms per layer in total
(4.2 s ÷ 48 warm), while the GPU routed Q4 work for 64 tokens is only a few ms.
**Prefill is dominated by serialized expert I/O, and the NVMe sits idle while
the GPU runs attention, HC, and router.**

**Proposal P1 — ANE lookahead prefetch for prefill.**

- As soon as layer L's MLP input (`pb.hcOut`, 64×2560) exists, the ANE runs a
  B=64 predictor for layer L+1 and, when profitable, L+2. The prefetch pool
  (`prefetchExpertKeys` and the existing L2 staging) then issues reads for the
  predicted union minus what is already resident.
- Those reads run concurrently with layer L's synchronous loads, its GPU routed
  MoE, its all-reduce, and layer L+1's attention/HC/router. When layer L+1 routes,
  most misses are already in flight or resident.
- Exactness: actual routing is unchanged. The predictor only changes
  cache residency, which existing parity tests already show to be
  output-invariant.

**Predictor options** (memory is the binding constraint; nodes peak at
4,396–5,088 MiB against a 5,222.4 MiB cap):

| Predictor | Input | ANE weights/node | Expected recall | Why the ANE helps |
|---|---|---:|---|---|
| R0: router(L+1) on L's MLP input | `pb.hcOut` (2560) | 48×512×2560 INT8 ≈ **63 MiB** (FP16 126) | Unknown; measure (top-12/14 per token, union over 64) | One tiny model per layer; runs while GPU is busy |
| R1: full HC(L+1)+router(L+1) on L's wide residual | wide (10240) | existing fused t1 set ≈ **421 MiB** | Higher | Off-path use of the B=64 fused models already built; their 7 router-tolerance failures no longer matter |

R0 is the default candidate for memory reasons. R1 is used only if R0 recall
is insufficient and the cache budget can give up the space.

**Expected gain (bound, to be verified).** If prediction were perfect and
reads fully overlapped, prefill per layer would tend toward
max(NVMe, GPU + host) instead of their sum. With NVMe ≈ 35–50 ms/layer and
non-I/O ≈ 35–50 ms/layer (inferred from the ~87 ms/layer total and the ~76 ms
group-MoE interval), the ceiling is **about 25–40% off warm prefill, about 4.2 s → 2.6–3.2 s
for the canonical prompt**. TTFT drops by the same absolute amount. A larger share
applies to long agent prompts (OpenCode 6,571 tokens currently takes 518.9 s), which are
pure prefill. Mispredictions consume NVMe bandwidth, so the realistic figure
will be lower.

### 2.2 Decode: deeper lookahead without GPU cost

Decode already relies on a GPU speculative L+1 router
(`spec.router_overlapped`, **8.35 ms/token of GPU time**). It is load-bearing:
full spec routing saved about 24 ms/token of miss time compared with the fast variant.
Two limits remain:

- **The lead time is one layer (~1.9 ms).** A queue of 4 misses at 0.6–1.2 ms each does not fit,
  which is where the remaining **14–16 ms/token of unhidden NVMe** comes from.
- **L+2 on the GPU (`TTDD_SPEC_ROUTER_L2_TOPK`) adds more GPU queue time**, and stays off by default.

**Proposal P2 — ANE L+2/L+3 lookahead added to (not replacing) the GPU
L+1 probe.** The GPU L+1 spec router stays as it is, so current prefetch quality
is preserved. The ANE predicts layers L+2 (and optionally L+3) from the same
wide residual, B=1, asynchronously on its own queue (the pattern in
`ANESpeculativeRouterEngine.tryLaunchLookahead`). Its picks go to the
low-priority prefetch lane and L2 staging (ranks 11–18 already stage into the
`mmap` L2 with no L1 cost). The 2026-12-06 `ane-spec-router` artifact was
removed as rejected without a recorded measurement. It was apparently used as a
*replacement* for the GPU probe, which is not what this proposal does.

**Expected gain (bound).** Hiding a third to half of the unhidden misses gives
**about 5–8 ms/token**, i.e. 10.4–10.7 → about 11.0–11.6 tok/s on the canonical prompt.
Moving the L+1 probe itself to the ANE is a separate experiment: it is worth
at most the part of the 8.35 ms that is not already hidden behind the
all-reduce, and it risks lower prefetch accuracy.

## 3. What the ANE contributes, and what it does not

The core gain is **expert-I/O scheduling**. A GPU predictor could provide the
same scheduling. The ANE matters because:

- in prefill the GPU is 72–84% busy, and R1 would cost tens of ms per
  layer on the GPU;
- in decode, every extra GPU probe lengthens the serial GPU queue. A deeper
  lookahead is affordable only on an idle engine.

If Phase 0 shows that an R0-sized predictor costs <0.5 ms/layer on the GPU
in prefill, the GPU should run it and the ANE question becomes moot. That
outcome should be accepted rather than forcing ANE use.

## 4. Plan and gates

**Phase 0 — measure before building (GPU only, no ANE code):**

1. Instrument prefill per layer: router-ready → loads-done (NVMe wait),
   GPU routed time, attention/HC time, using the existing causal profiler.
2. **Oracle ceiling:** run the canonical prompt twice. On the second run, prefetch
   layer L+1's *true* expert union (recorded on the first run) when layer L starts,
   after clearing the cache to the cold state. This gives the maximum
   achievable P1 gain with perfect prediction.
3. Offline recall: replay `TTDD_ROUTE_TRACE_LAYER` traces against R0/R1
   predictors computed on the GPU (or CPU offline). Report union recall,
   precision, and extra bytes for top-10/12/14 per token.
4. For P2: the same oracle method in decode (true L+2 routes injected into the
   prefetch lane) for the 512-token canonical run.

**Go/no-go:** continue only if the oracle shows ≥15% prefill (or ≥5%
decode) improvement and a realistic predictor reaches ≥85% union recall.

**Phase 1 — implementation:** GPU predictor first (simplest, same
scheduling), then ANE R0. Keep whichever wins in a paired A/B.

**Phase 2 — qualification:** interleaved paired A/B (cold and warm),
frozen 5/5 and promoted 12-token gates exact, output SHA identical, zero
new swap, peak ≤5,222.4 MiB, ANE placement verified (fail closed to "no
prediction", never to wrong routing).

## 5. Longer-term: where ANE FLOPs would actually matter

`DistributedBackend.maxBatchTokens = 64`. Each 64-token prefill batch
re-reads nearly the whole per-layer expert union, so long prompts pay expert
I/O roughly once per 64 tokens. Raising the batch to 256–512 tokens would cut
expert bytes per token several-fold (the union saturates at 512 experts per
layer). Prefill would then become compute-bound, which is the only regime where
the ANE's dense FP16 throughput is a natural fit (and batch-dispatch costs
amortize). That change needs activation memory, new fixed-shape artifacts, and
a fresh parity story for the composed stages, so it belongs in a separate design
after P1/P2.
