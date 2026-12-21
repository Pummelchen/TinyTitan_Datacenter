# Mistral 5 Nano four-session 256K serving — implementation plan

Date: 2026-12-20

Status: proposed implementation plan. This document adds no code and makes no
performance claim. It builds on the 2026-12-20 performance plan, the existing
Mistral serving path, and the batch2/4/8 experiments.

## 0. Assumptions and priority

- **“256K context” is interpreted as 256K tokens = 262,144 tokens per
  session**, matching `ServeCommand.maxPromptTokens`. If a literal 256 KiB /
  256-token cap is intended, the context/memory arithmetic below shrinks; the
  session and scheduler architecture is unchanged.
- Four independent coding sessions. Each has its own KV state, indexer state,
  position, wide-residual stream, sampling state, and stopping state. They share
  the loaded trunk/member weights, the expert cache, and the four-rank ring.
- Priorities, in order:
  1. Maximize combined decode tok/s across the four sessions.
  2. Maximize decode tok/s per session (fairness, no starvation).
  3. Maximize prefill throughput.
- Quality constraints are unchanged: BF16 trunk, native MXFP4 routed experts,
  FP32 accumulation, no KV quantization, no pruning, no re-quantization, and
  token-exact output relative to the single-sequence reference.
- No MTP in the four-session path. The four sessions are the source of
  independent batch work.
- The Qwen serving path is not changed. `parallel-four` is a Mistral-only,
  initially opt-in serving path.
- The four-session target is a **batch-of-four session engine**, not four
  independent `ttdd` servers and not eight lockstep lanes.

Current baseline for comparison:

- single-stream short-request decode: the latest 32-token default measured
  ~6.0 tok/s; earlier short-context runs measured 9–10 tok/s; decode at the
  real 11K context is still unmeasured;
- the current batch64-model decode measured ~4.1 tok/s on the same short
  request, versus ~6.0 tok/s for the default single model;
- the opt-in parallel-eight scheduler measured ~7.8 tok/s aggregate decode in
  its 8-request run, with ~1.1 GB swap and a prefill-dominated request; its
  single-stream reference at the time was ~9.16 tok/s;
- the existing eight-session path is not a production baseline, and the current
  batch4 model is a four-position-of-one-sequence path, not four independent
  sessions.

## 1. Target budget and resource floor

### 1.1 Ideal four-session resource floor at 256K

For four active tokens (one per session) in a batch, with the 256K per-session
indexer cap:

| Term | Per-token amount |
| --- | ---: |
| Trunk read, amortized over four: 2.4 GiB / 4 | 0.600 GiB |
| Routed experts: 28 × 10 × 835,584 B | 0.218 GiB |
| Indexer scan: one 128 MiB scan per session/token | 0.125 GiB |
| Selected K/V rows (cold upper bound, small) | ~0.004 GiB |
| **Total** | **~0.947 GiB ≈ 1.017 GB** |

At 100 GB/s per node, the memory term is ~10.2 ms/token. The four-session
ring uses two pair allreduces per attention/FFN phase: per batch
`72 phases × 2 pairs × ~0.20 ms = ~28.8 ms`, or ~7.2 ms/token. The ideal
memory+ring floor is therefore:

```
10.2 ms + 7.2 ms ≈ 17.4 ms/token
→ ~57 tok/s aggregate, ~14 tok/s per session
```

This is a resource floor with no GPU dispatch, host, expert-I/O, sampling, or
prefill overhead. It is not the initial qualification gate. It shows why
four-session batching can move aggregate throughput far beyond the
single-stream ~25–26 tok/s ceiling.

The 256K indexer cost is material: four 256K sessions have the same total
indexer RAM as one 1M session (4 × 128 MiB = 512 MiB), which is the intended
RAM-saving property.

### 1.2 Memory budget per node

| Item | Size | Location |
| --- | ---: | --- |
| Text trunk (shared) | ~2.24 GiB | RAM |
| Embedding table | ~0.38 GiB | mapped/page cache; keep evictable |
| Four indexer-key stores | 4 × 128 MiB = 512 MiB | RAM |
| Four KV stores | 4 × 512 MiB = 2 GiB | SSD files |
| Selected K/V hot-row cache (shared) | ~0.125 GiB | RAM |
| Expert L1/L2 cache | 1.0–1.5 GiB | RAM; tune to the largest zero-swap value |
| Decode/prefill workspace | target ≤0.5 GiB | RAM; must be measured for batch4 |
| Runtime/process + OS margin | remaining | RAM |

Per-session 256K state:

- indexer keys: 8 sparse layers × 65,536 rows/rank × 256 B = 128 MiB;
- KV: 8 sparse layers × 65,536 rows/rank × 1,024 B = 512 MiB on SSD.

Four sessions therefore add 512 MiB of indexer RAM and 2 GiB of KV files per
node. The 8 GiB node still has to hold the normal process/OS/working-set
margin. The plan must qualify zero swap with the expert cache at the largest
value that fits; do not assume the current 1.5 GiB cache survives four 256K
sessions. It is acceptable to start four-session mode with a 1.0 GiB expert
cache and raise it only after a zero-swap measurement.

The 2026-12-20 batch-prefill run with a 256-position chunk reached ~4.6 GB peak
swap during prefill and settled at ~1.57 GB; zero-swap is not yet qualified
even for one session. Four 256K sessions must not be assumed to fit: the
four-session mode needs its own fresh-server and sustained footprint/swap
qualification.

The 256K cap must be enforced at the session model, KV storage, indexer
storage, and scheduler. Do not allocate 1M state per session.

## 2. Architecture

### 2.1 Session slots and state

Add a four-slot session model with:

- request/session ID, priority, state (queued, prefilling, decoding, done),
  prompt length, generated-token count, position, max tokens, sampling state,
  and last logits;
- per-session wide-residual stream, GDP state, sparse-attention state,
  indexer-key storage, and KV storage;
- a per-session expert-record provider over the shared expert cache.

Shared objects: loaded weights, context, collectives, final readout, LM head,
expert cache, and the ring transport.

Do not use `Mistral5NanoBatch4Model` / `Mistral5NanoBatch4BlockExecutor` state
as the four-session state container. That path represents four sequential
positions of one sequence and has one attention state. Reuse its batch4
kernels (GEMV, FFN, MoE, GDP, sparse projections) and its exactness tests as
primitives.

`Mistral5NanoBatch64Model` with `sequenceCount=4` is a useful scaffold because
it already owns per-sequence position arrays and per-sequence KV/indexer
objects in the batch8 block executor. However, its independent decode path is
currently hard-coded to eight lanes and all-visible positions ≤2,048. Do not
assume that path is a four-session implementation.

### 2.2 Scheduler and priority policy

Rank 0 owns the scheduler; all four ranks execute the same batch descriptor.
The scheduler has four slots and a FIFO queue of waiting requests.

**Decode first (priority 1):**

- The decode-ready set is every slot with a prefilled next token pending.
- Run one token per ready session per decode step; no session gets more than
  one token per step.
- Active decode batch size is `D = 1…4`. Use batch1, batch2, or batch4,
  measured; for `D=3`, use batch4 with an inactive/masked lane or batch2+1,
  whichever profiles better. Never pad a finished/stopped session with an EOS
  token just to reach eight.
- No prefill work takes a lane from a decode-ready session.

**Per-session decode (priority 2):**

- All ready sessions advance fairly; round-robin admission for queued
  requests.
- A session that finishes leaves the batch at the next token boundary and its
  slot is reusable.
- A stopped session must not consume decode compute or delay the other three.

**Prefill (priority 3):**

- Decode-ready sessions always own their lanes; prefill never displaces a
  decode token. A full `D=4` decode batch blocks prefill.
- Phase 1–3 may run prefill only in separate phases when `D=0`; mixed
  decode/prefill lanes are not required for the first correctness gates.
- Phase 4 adds idle-lane prefill: when `D<4`, unused lanes may advance queued
  sessions' prompt tokens or a prefill chunk. A configurable prefill share is
  an explicit opt-in only if it does not reduce decode-ready progress.
- With four continuously decoding sessions, queued prefill waits until a slot
  is free or the decode batch has idle lanes. This is the consequence of the
  decode-first priority.

**Batch timing:** do not wait for a fixed batch window when decode is ready.
Use a window only for request admission/prefill coalescing.

### 2.3 Batch execution

Add a four-session independent decode model with per-session state arrays:

- batch4 dense/GEMV/FFN/MoE kernels, with per-session attention/GDP state;
- per-session sparse projections, indexer work, selected K/V, and LSE combine;
- two paired allreduces per attention/FFN phase (reduce4), preserving the
  reference per-token reduction order;
- shared expert cache and per-session expert records;
- batch4 embedding and batch4 LM head, with per-session logits/argmax.

The existing `Mistral5NanoBatch8BlockExecutor.forwardIndependentOneToken`
shows the intended split: per-sequence attention/GDP state, batched FFN/MoE
and shared weights. Use it as the correctness template, but instantiate a
batch4 lane count with batch4 kernels. The independent path currently rejects
positions >2,048 and always requires eight streams; both are Phase 2/3 work.

Use the existing exact pair allreduce (`allReducePair`) for session pairs.
Do not merge four payloads into one oversized frame. The measured paired
protocol is only ~18–22% faster than two singles, and payloads above the
inline threshold switch to bulk/FEC.

### 2.4 Long-context sparse path at 256K

For each sparse layer and session:

- positions ≤2,048 use the replicated all-visible KV fast path, skipping the
  sparse query/partial gathers;
- positions >2,048 use exact DCP: local query gather, indexer scan and exact
  top-k merge, selected local K/V gather, partial attention, and FP32 LSE
  combine;
- the four sessions keep separate indexer-key stores and KV files; exactness
  tests must confirm no cross-session state.

At 256K the indexer scan reads ~128 MiB per session per token (the 1M design
estimates 0.5 GiB/token/node for one session; 256K is one quarter of that).
The indexer scan is therefore part of the decode resource floor, not a
free operation. Batch indexer work across the four sessions only where it
preserves exact indexing; at minimum, keep it on-device and avoid per-token
host copies.

### 2.5 Prefill

The current serving scheduler only uses the batch64 prefill target when
`promptCount == 8`; four sessions otherwise fall back to one-token-at-a-time
prefill. The new path must:

- generalize batched prompt chunks to four sessions (not only eight);
- extend the existing long-context DCP batch-prefill fallback to the
  four-session state layout;
- transfer prefill state into the per-session decode states without
  recomputing the prompt;
- run prefill only under the priority-3 policy above.

The existing `Mistral5NanoBatch64Model.forwardBatchedSequences` can process
four independent sequences if the batch has 64 total positions in multiples
of eight (for example, four × 16-token chunks). The scheduler must generate
those chunks and handle prompt lengths that are not multiples of eight.

The latest prefill work provides a batch-prefill state export/import path for
one sequence and a long-context DCP fallback. Extend both to four sessions:
one session must not export/import another session’s state.

The existing performance-plan target of 15–17 tok/s is an 11K-prompt target,
not a 256K-prompt target. A 256K prompt is a capacity/prefill stress and is
expected to be much slower; measure and report it separately. Do not weaken
decode priority to chase prefill.

### 2.6 Context limit plumbing

Every Mistral batch/session path currently validates against the full
`Mistral5NanoModelGeometry.contextLength` (1M). Add a `contextLimit` parameter
and use `262,144` for the four-session mode:

- session model position guard;
- KV file `maximumRows = contextLimit / worldSize`;
- indexer `maxIndexerRows = contextLimit / worldSize`;
- scheduler prompt+max-token validation;
- prefill chunking and state export/import.

The request is rejected, not silently truncated, when
`promptTokens + maxTokens > 262,144`.

## 3. Current code gaps to address

These are the concrete gaps between the current tree and this plan:

1. `Sources/CLI/ServeCommand.swift` has only `single-stream` and
   `parallel-eight`; add `parallel-four`.
2. `Sources/CLI/Mistral5NanoServeCommand.swift` hard-codes an eight-session
   scheduler, batch shape, and batch window; it must support four slots and
   variable active batches.
3. `Mistral5NanoServeControl.maximumSequences` is 8; the four-session mode
   needs a four-session/control descriptor with the same rank-0-owned
   scheduling contract.
4. `Mistral5NanoBatch64Model` has no `contextLimit`; its guards use the full
   1M context. Its independent decode uses the batch8 independent path.
5. `Mistral5NanoBatch8BlockExecutor.forwardIndependentOneToken` requires
   exactly eight streams/positions and rejects positions >2,048.
6. `Mistral5NanoBatch4Model` / `Mistral5NanoBatch4BlockExecutor` are a
   four-position sequential path with one attention state; they are primitives,
   not a four-session state container.
7. The current scheduler's four-session prefill falls back to single-token prefill
   because the scheduler only uses batch64 prefill for `promptCount == 8`.
8. Per-sequence batch-prefill state transfer exists for one sequence; it needs
   a per-session version for four slots.
9. The eight-session path currently exhibits swap and batch8 decode is slower
   than single-stream; fixing memory pressure is part of the four-session
   qualification, not an afterthought.

## 4. Work packages

Critical path: **P0 → P1 → P2 → P3 → P4 → P5**. P4 prefill work can begin
after P1 if the state-transfer contract is stable, but it must not change the
decode kernels or take priority over P2/P3. The first useful performance
measurement is P2; P3 makes it valid at the requested 256K context; P4 makes
the system sustain mixed-length four-session traffic and prefill.

### P0 — contract, cap, harness, baseline

- [ ] Add `parallel-four` to the serving-path enum/CLI. Keep single-stream
  as the default until the gates below pass.
- [ ] Enforce the 256K-token cap and thread `contextLimit` through session,
  KV, indexer, scheduler, and prefill validation.
- [ ] Add a four-session benchmark harness with distinct deterministic
  prompts, seeds, token counts, and hashes; report aggregate decode,
  per-session decode, prefill tok/s, TTFT, inter-token latency, active batch,
  swap, footprint, SSD reads, ring calls, and GPU time.
- [ ] Extend the serving trace to identify session slots and batch sizes;
  never log only an eight-request batch shape.
- [ ] Preflight node health, ring/BPF, disk, and free space for the model
  package plus 2 GiB of four-session KV files per node.
- [ ] Record current single-stream and parallel-eight baselines.

Exit gate: the four-session option exists, refuses over-cap requests, and the
baseline is reproducible. No performance claim yet.

### P1 — four-session state, scheduler correctness, and slot lifecycle

- [ ] Add four independent session states with per-session KV/indexer storage,
  positions, wide-residual streams, and sampling/stop state.
- [ ] Use the existing per-sequence batch64/batch8 model state as the initial
  correctness scaffold. For the first validation, advance each session with
  the existing sequential single-token forward; this is intentionally not the
  final performance path.
- [ ] Implement slot admission, completion, reuse, cancellation, and reset of
  KV/indexer state. Clear files/indexer counts at reuse; do not leak a
  previous session’s state.
- [ ] Rank-0 scheduler and replicated control protocol for four slots:
  decode-ready set, active mask, prompt chunk, position, completion, cancel.
- [ ] Implement the decode-first / prefill-when-idle policy from §2.2.
- [ ] Tests: 1/2/3/4 active sessions; distinct prompts; same-prompt isolation;
  completion and refill; 256K cap boundary; no cross-session KV/indexer
  leakage; four-rank agreement.

Exit gate: four sessions at 256K state capacity (using short prompts plus
state/limit tests first) are token-exact against the single-sequence
reference, with no cross-talk. This phase makes no speed claim and may be
slow.

### P2 — four-session batched decode

- [ ] Add a four-session independent model/block executor using batch4
  GEMV/FFN/MoE kernels and per-session attention/GDP state. Reuse the batch4
  primitive tests and kernel code; do not change the sequential batch4
  speculative path.
- [ ] Implement batch4 embedding, LM head, and per-session greedy/sampling
  collection paths.
- [ ] Implement `reduce4` via two exact pair allreduces per attention/FFN
  phase; verify reduction order per session.
- [ ] Add per-session expert record providers, shared cache, and union
  prefetch/dedup for four sessions. Measure hit rate and per-session expert
  bytes; do not assume batch sharing removes route-dependent expert traffic.
- [ ] Add active-lane handling for `D=1,2,3,4`; do not process finished
  sessions as EOS padding.
- [ ] Tests: every block class (GDP/dense/MoE/no-FFN/sparse) and the full
  model, four independent sessions vs four single-token references; physical
  four-rank ring; batch2 and batch4.

Exit gate: four-session short-context decode is exact, zero-swap, and
aggregate throughput exceeds the current default single-stream baseline on
the same short prompt/context. Record the aggregate/per-session frontier at
batch2 and batch4 and continue toward the historical 9–10 tok/s short-context
single-stream level.

### P3 — 256K long-context decode

- [ ] Extend the four-session independent sparse path to positions >2,048
  using exact DCP: query gather, exact top-k merge, selected K/V gather,
  partial attention, and LSE combine per session.
- [ ] Batch indexer/projection work across sessions where exact; keep the
  indexer-key stores and KV files per session.
- [ ] Implement selected-row KV reads and hot-row cache behavior at 256K;
  no full KV scans.
- [ ] Add boundary tests at 2,047 / 2,048 / 2,049, 4K, 32K, and 262,144
  positions. Use direct state/seed fixtures where a full 256K prefill would
  make the test impractical, then do a real 256K prefill/decode test.
- [ ] Measure memory, swap, disk, per-session indexer RAM, and ring
  collectives at 256K.

Exit gate: four sessions at 256K are exact, zero-swap, and free of
cross-session state leakage; the 256K decode resource floor and measured
throughput are recorded.

### P4 — priority scheduling, continuous refill, and prefill

- [ ] Replace static batch-to-completion with token-boundary refill: a
  finished session leaves and a queued request can use the slot without
  restarting the other sessions.
- [ ] Enforce the priority policy: decode-ready slots always run; prefill
  never displaces a decode token; a full decode batch blocks prefill. Enable
  idle-lane prefill and keep it only if it is exact and aggregate decode does
  not regress; otherwise it stays opt-in.
- [ ] Generalize batch prefill to four sessions and long-context DCP; batch
  prompt chunks up to the established 64-position target; handle leftovers.
- [ ] Transfer per-session prefill state into the four-session decode state;
  verify one session cannot import another’s state.
- [ ] Tests: mixed prompt lengths, uneven max-token limits, early stopping,
  cancellation, repeated refill, sustained four-session load, no starvation.
- [ ] Measure prefill tok/s and TTFT separately from decode; keep the
  existing 11K prefill plan target (15–17 tok/s) as a separate goal, not a
  256K claim.

Exit gate: sustained four-session operation is exact and zero-swap; the
aggregate/per-session decode and prefill numbers are reported under a
reproducible scheduler policy.

### P5 — tuning and qualification

- [ ] Tune expert-cache size, batch2 vs batch4, `D=3` lane handling, ring
  pair usage, prefill chunk size, and workspace within the memory cap.
- [ ] Choose the largest expert cache that zero-swaps with four 256K sessions.
  Lower the cache before lowering the context cap; never silently truncate.
- [ ] Run sustained four-session, 256K-context qualification, including swap,
  disk, ring error/retransmit, and per-rank output checks.
- [ ] Produce the final benchmark report, update the docs index, and promote
  `parallel-four` from opt-in only after the gates pass.

## 5. Test matrix

| Dimension | Cases |
| --- | --- |
| Active sessions | 1, 2, 3, 4 |
| Context | 2K, 32K, 256K |
| Prompt length | short; 2,047/2,048/2,049 boundary; 32K; 262,144 |
| Prompt mixing | equal prompts; distinct prompts; very uneven lengths |
| Batch behavior | static all-to-completion; early stop; refill; cancel |
| Sampling | greedy/argmax; temperature/top-k/top-p path |
| Runtime | four physical ranks; ring errors/retransmits; zero swap |
| Comparison | each session vs a single-sequence reference on the same prompt/context |

For every case record: per-session token sequence/hash, aggregate decode tok/s,
per-session decode tok/s, prefill tok/s, TTFT, inter-token p50/p95, active
batch, expert-cache hit rate, SSD bytes, ring bytes/errors, GPU time, peak
footprint, and swap.

## 6. Risks and fallbacks

- **Memory/swap:** four 256K sessions are close to the 8 GB envelope. Fallback
  order: lower expert cache, lower workspace/prefill chunk size, reduce pinned
  embedding pages, then temporarily reduce active sessions. Do not silently
  reduce the context cap.
- **Long-context correctness:** DCP top-k, selected-row gather, and LSE combine
  must be exact per session. Isolate with 2,048-boundary tests before a 256K
  run.
- **Ring scheduling:** four sessions multiply collectives. Keep one rank-0
  schedule, deterministic pair ordering, and no eight-lane assumptions.
- **Scheduler starvation:** decode-first can queue a new prefill behind four
  long-running decode sessions. Expose that policy and measure it; add a
  bounded prefill share only if the product requires it.
- **Current eight-lane memory retention:** do not copy the parallel-eight
  scheduler’s fixed batch/allocations. Four-session qualification must include
  footprint and swap evidence from a fresh server and sustained runs.
- **Prefill:** 256K prompt prefill is a capacity stress, not an interactive
  target. Keep it separate from the 11K prefill target; do not let it change
  decode priority.
- **Regression:** preserve the single-stream, batch2, batch4 sequential, and
  Qwen serving paths and their exactness suites.

## 7. Definition of done

The four-session Mistral path is done when:

1. four independent 256K-token sessions run concurrently with token-exact
   per-session output on all four ranks;
2. the scheduler enforces decode-first, fair per-session progress, and the
   stated prefill policy;
3. node memory is zero-swap in sustained runs and the KV/indexer/disk budgets
   are respected;
4. the reproducible benchmark reports aggregate decode together with
   per-session decode, ITL, TTFT, and prefill;
5. `parallel-four` is qualified and documented, while `parallel-eight` and
   single-stream remain available for comparison.

The ideal four-session 256K floor is ~57 tok/s aggregate / ~14 tok/s per
session before implementation overhead. Closing the gap to that floor is the
long-term goal; the first gates are correctness, zero swap, and an aggregate
decode improvement over the current single-stream baseline.

## Sources

- [Mistral 5 Nano runtime design](2026-12-18-mistral5nano-runtime-design.md)
- [Mistral 5 Nano serving integration and parallel-eight results](2026-12-19-mistral5nano-serve-integration.md)
- [Mistral 5 Nano performance plan](2026-12-20-mistral5nano-performance-plan.md)
- [Mistral 5 Nano theoretical decode ceiling](2026-12-20-mistral5nano-theoretical-decode-ceiling.md)
- [Mistral batch4 primitives](2026-12-19-mistral5nano-batch4-gemv.md)
- [Mistral batch8 primitives](2026-12-19-mistral5nano-batch8-gemv.md)
- [Mistral route overlap](2026-12-19-mistral5nano-route-overlap.md)
- [Mistral ring latency](2026-12-19-mistral5nano-ring-latency-investigation.md)
- [Hardware capability inventory](2026-12-04-capability-inventory.md)
