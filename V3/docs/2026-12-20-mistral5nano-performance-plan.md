# Mistral 5 Nano prefill/decode performance plan (2026-12-20)

## Decision

Mistral 5 Nano serving must meet Qwen-class throughput on the **real 11,191-token
"my prompt"** request on the four-node TP4 ring:

| Metric | Current | Target |
|---|---:|---:|
| Prefill | ~6 tok/s | **15–17 tok/s** |
| Decode after that prompt | to be measured at the 11k context; short-context historical peak 9.16 tok/s | **9–11 tok/s** |
| Quality | BF16 trunk/KV, FP32 accumulation, native MXFP4 experts, no KV quantization | **unchanged; output parity required** |

These are acceptance gates on the fixed 11k prompt, not synthetic short prompts.
The Qwen 15–17 prefill / 9–11 decode figures are the comparison target supplied
by the owner.

Measured current prefill from rank-0 live metrics: 1,011 prompt tokens in 180 s
= 5.63 tok/s; earlier 26-token requests measured ~4.6–5.6 tok/s. At 15–17 tok/s
the 11,191-token prefill takes roughly 11–12 minutes; at 6 tok/s it takes
~31 minutes. This is the primary issue.

## What the measurements already establish

- The current default `Mistral5NanoModel` prefill advances **one prompt token at
  a time** through all 40 blocks. Its long-context DCP sparse attention works,
  but there is no batch-of-prompt-positions execution.
- The batch64 target (`Mistral5NanoBatch64Model`) is block-major over eight
  8-token chunks and shares expert reads across 64 positions. Its target-only
  floor was **0.107 s/position (~9.3 positions/s)** with a 512-slot cache and
  sorted+8-worker reads; the batch8 target floor was ~0.15 s/position.
- The batch64/8 block executors currently use only all-visible sparse attention
  for their batched forward path. They reject positions above 2048. Long-context
  DCP exists only in the single-token executor; that is why the 11k prompt falls
  back to token-at-a-time prefill and previously failed at position 2048.
- A simple move to GPU I/O is not a win: integrated MTLIO was
  **7.94 vs 9.93 tok/s** decode and bulk MTLIO was **17.92 ms vs 9.33 ms** warm
  parallel `pread`. Only the async MTLIO + private-slot micro-overlap is
  promising (0.818 ms load + 0.597 ms GEMV → 0.909 ms concurrent).
- At 11k prefill the monitor showed GPU ~41%, P-CPU ~68%, E-CPU ~36%,
  TB4 ~0.02 GB/s, SSD ~0.46 GB/s, RAM ~77%. This is a latency/serialization
  profile, not a saturated hardware profile.

## Plan

### P0 — Freeze the test and find the bubble (1–2 days)

1. Capture the exact 11,191-token token-ID request from the UI session and
   store its hash/token count; use it for every gate. Do not substitute the
   26-token canonical prompt.
2. Add stage timings for that request: embedding, per-block GDP/sparse attention,
   MoE expert read/wait, FFN GEMV, ring collectives, host dispatch, and decode.
3. Measure the current Mistral and Qwen paths on the same request and the same
   generated-token window (64 and 512 tokens), three runs, median.
4. Establish decode baseline at the 11k context; the short-context 9.16 tok/s
   historical number is not assumed to hold there.

Exit: a reproducible benchmark command and a per-stage profile showing the top
three exposed costs.

### P1 — Batched long-context prompt prefill (highest value)

1. Extend batched sparse/GDP attention to a **batch of sequential prompt
   positions** with causal masking and DCP top-k beyond 2,048 positions.
   Preserve the per-position indexer selection and exact score arithmetic.
2. Use block-major prompt chunks (8/16/32/64 positions) with a shared expert
   cache and per-block reset. This is known-token prefill, not speculative
   verification.
3. Wire the batch64 prompt path into the default single-stream serve path for
   the fixed 11k prompt; keep the single-token path for short/fallback cases.
4. A/B against the current 6 tok/s path and validate exact prefill outputs and
   the next generated tokens.

Hypothesis: batched prefill raises GPU utilization and expert-read union reuse,
moving prefill from ~6 to ~9–11 tok/s on the 11k prompt. The known short-context
batch64 floor of 9.3 positions/s is the first checkpoint; reaching 15–17 needs
P2/P4 too.

Kill criterion: if batched long-context prompt prefill is exact but below
~9 positions/s with the batch64 target, stop adding batching knobs and move
directly to the expert/kernel workstreams.

### P2 — Expert bandwidth, overlap and cache

1. For batched prompt positions, use a cache large enough for the 64-position
   union per block (e.g. 512 slots); measure hit rate, expert bytes, wait time,
   and footprint.
2. Overlap expert reads with attention/FFN and with the next block where exact
   and safe. Evaluate sorted reads and worker counts; do not assume more workers
   help.
3. Re-evaluate a lossless compressed expert representation for prefill
   (LZMESH-style); native MXFP4 must remain the decode precision. No quality
   loss is allowed.
4. Only after the batched pipeline exists, test the async MTLIO + private-slot
   design as an A/B; a plain MTLIO swap is already a measured regression.

Hypothesis: union/overlap work moves prefill from ~9–11 toward ~13–15 tok/s.
The batch64 target's measured 0.107 s/position is an expert-I/O-bound starting
point, not the final floor.

### P3 — Decode at the 11k context

1. Measure the current single-token decode on the same 11k prompt. Optimize the
   long-context DCP sparse path first: indexer, top-k gather, sparse attention,
   and ring collectives at every decode position.
2. Keep the 4-stream residual, BF16/FP32 and native MXFP4 arithmetic unchanged;
   batch only where per-position accumulation order and outputs remain exact.
3. Evaluate a small decode batch only where a causal/draft-free formulation is
   exact; single-stream speculative MTP is out of scope.
4. Target **9–11 tok/s** at the 11k context, not merely the historical 9.16
   short-context result. Report per-token latency and the full decode wall time.

### P4 — Kernel/device headroom to reach 15–17 prefill

1. Batch/fuse the remaining Mistral GPU kernels (GDP projections, sparse q/k/v,
   MoE gate/up/down, wide residual) for 8/64 positions; reduce command-buffer
   and host dispatch count.
2. Evaluate ANE placement for selected prefill stages only if the batched GPU
   path cannot reach the target. Device placement is unrestricted, but every
   candidate must pass exactness, determinism, memory and 11k-context gates.
3. Reduce the P-CPU host path (fewer per-token command encoders, batched
   collectives, ring message size) while keeping TB4 as raw L2 only.

The order is deliberate: batching and expert reuse first, then overlap, then
ANE/device offload. Without batched work, moving I/O to the GPU or adding
collective bandwidth only changes which stage idles.

### P5 — Qualification and rollout

Pass all of these together on the fixed 11k prompt and four physical ranks:

- prefill **≥15 tok/s** (stretch 17);
- decode **≥9 tok/s** (stretch 11) at the 11k context;
- no quality loss: unchanged precision contract and exact vs the current
  reference for deterministic greedy and fixed-seed sampling; token and logit
  comparison where available;
- no new swap; documented per-node footprint and peak;
- short-prompt regression check against the current single-stream peak;
- all four ranks agree on token counts, exactness and timing; no rank is left
  degraded.

Rollout is default-off until the 11k gate passes; the existing single-stream
path remains the fallback.

## Benchmark matrix

| Case | Prompt | Generated window | Purpose |
|---|---|---|---|
| Primary | exact 11,191-token "my prompt" | 64 and 512 tokens | prefill and decode acceptance |
| Comparison | same prompt through Qwen | same windows | apples-to-apples owner target |
| Correctness | fixed prompt and fixed seeds | 64 tokens | exactness vs current reference |
| Regression | 26-token canonical prompt | 64 tokens | no short-prompt regression |
| Memory | 11k prompt, 512 decode | 3 runs | footprint/swap/peak |

## Acceptance semantics

- Prefill rate = prompt tokens / time from first compute after tokenization to
  final prompt logits (TTFT reported separately).
- Decode rate = generated tokens / time after prefill to final token, excluding
  the first-token sample.
- Every result is a median of at least three physical four-rank runs; report
  all ranks and the slowest rank.
- Quality is not traded for speed: no KV quantization, no reduced-precision
  trunk, no approximate top-k, no speculative output substitution.
- Resource utilization is diagnostic; tok/s on the fixed prompt is the gate.
  The intended profile is materially higher GPU/ANE and TB4/SSD utilization
  during prefill, with P-CPU no longer the dominant serial bottleneck.

## Immediate next three experiments

1. P0 stage profile on the exact 11k prompt; capture the token-ID fixture.
2. P1 batch-of-prompt-positions DCP prefill on the short-context batch path;
   verify exactness before timing.
3. If exact, A/B the 11k prefill against ~6 tok/s; then add the 64-position
   expert union/cache and measure the next bottleneck.

## P1 checkpoint — batch64 prompt prefill (2026-12-20)

Implemented and physically tested on four ranks, opt-in through
`MISTRAL_SERVE_BATCH_PREFILL=1` with a 512-slot expert cache:

- `Mistral5NanoBatch8BlockExecutor` now has a long-context DCP fallback for
  positions above 2,048; batch FFN/MoE work remains batch-8.
- `Mistral5NanoServeCommand` uses `Mistral5NanoBatch64Model` sequence 1 for
  batched prompt chunks, then decodes one token at a time.
- `Mistral5NanoRunCommand` can replay captured token-ID fixtures through
  `MISTRAL5NANO_PROMPT_IDS_FILE`.

Measured (synthetic repeated-text prompts, not the owner's 11k fixture):

| Prompt tokens | Path | Prefill |
|---:|---|---:|
| 26 | single fallback (batch model) | 3.96 tok/s |
| 975 | batch64 prefill | 10.01 tok/s |
| 2,415 (crosses 2,048) | batch64 + DCP fallback | 9.43 tok/s |
| ~11k (owner fixture) | pending capture | — |

The current default single-token path was ~6 tok/s. The batch path is a real
improvement, but it has not reached 15–17 tok/s, has not been validated for
token/logit parity against the single reference, and has not measured decode
throughput after the 11k context. Those remain required before rollout.

The exact 11,191-token prompt from the owner still needs to be captured through
`MISTRAL_SERVE_CAPTURE_PROMPT`; the current capture file holds synthetic test
prompts.

## P2 checkpoint — union expert prefetch (2026-12-20)

With `MISTRAL5NANO_EXPERT_UNION=1` and `MISTRAL5NANO_UNION_WORKERS=8`, the
same 2,415-token synthetic repeated-text prompt measured **9.68 tok/s**
prefill, versus 9.43 without the union path. That is ~2.6% and does not change
the conclusion: the batch64 target floor is an expert-I/O/latency problem, and
compression or deeper overlap is still needed for 15–17 tok/s.

The exact 11,191-token owner prompt has not yet been captured. Reproducing the
stored long OpenCode prompt through the installed client produced a 2,242-token
request (both outside and inside the repository), so the missing context is
client-session-specific. The synthetic repeated-text results remain optimistic
because they reuse experts; they are not the owner-prompt acceptance gate.

## Compression check (2026-12-20)

Native MXFP4 expert records are already high-entropy. Three 835,584-byte
records compressed with zstd -3 to 800,755–806,196 bytes (~3.5–4.2%) and LZ4
produced no reduction. Lossless general compression is not a lever for the
expert-I/O bound prefill path; LZMESH-style domain compression would need a
different representation and was not assumed.

A realistic 2,242-token OpenCode request (captured from the installed client,
stored prompt plus client system/tool context) prefilled at ~9.25–9.4 tok/s.
It completed with 8 output tokens, but OpenCode immediately issued a
5,900-token follow-up, so the server's overwritten metrics did not preserve the
decode rate. This remains a long-context baseline, not the 11k acceptance run.

## P1b — larger prefill chunks (2026-12-20)

Generalized the block-major driver to `forwardPromptPositions`, so each block
retains its 512-expert cache across an arbitrary multiple-of-eight prompt chunk.
A 2,415-token synthetic prompt measured:

| Chunk positions | Prefill | Notes |
|---:|---:|---|
| 64 | 9.68 tok/s | union + 8 workers |
| 256 | **11.90 tok/s** | after tail-chunk fix |
| 512 | 9.40 tok/s at 1,024 tokens | slower; reverted to 256 |

The 256-position path is the current best. Peak swap approached ~4.6 GB during
the test and settled at 1.57 GB after completion, so memory/zero-swap
qualification is still open. These are repeated-text synthetic results; the
exact 11k owner prompt is still required for acceptance and for a real
expert-union read pattern.

## P3 decode baseline and sampler work (2026-12-20)

- Added an exact min-p sampler fast path for the fixed `top_p=1, top_k=nil`
  serving case; it skips full-vocabulary exp for logits below the min-p cutoff.
  A new test compares it against the legacy algorithm over 4,096 logits and 20
  seeds; all sampling tests pass.
- No decode speedup was measurable from that change alone.
- Short-request decode (32 tokens):
  - batch64-model decode: **4.14 tok/s** (4.14 with per-block reset)
  - default single-model decode: **6.02 tok/s**
- Keeping the expert cache across batch decode tokens regressed to **2.95 tok/s**
  because the persistent cache increased swap pressure; that change was
  reverted. The default single-model path is the faster decoder, but the batch
  prefill and single decode models do not share attention/expert state.
- Decode at the real 11k context and token parity remain open.

## P3b — decode ceiling and cache sweep (2026-12-20)

- Diagnostic greedy decode (env-only, not the production sampling contract):
  **5.98 tok/s** for 32 tokens, versus **6.02 tok/s** with fixed sampling.
  Sampling/all-gather is therefore not the decode bottleneck.
- Single-model 32-token decode across expert-cache sizes:
  - 32 slots: 5.35 tok/s, swap ~0.37 GB
  - 64 slots: 6.02 tok/s (best measured)
  - 512 slots: 2.06 tok/s, swap pressure
- The decode gap is model/host/expert-work bound, not sampler bound. Larger
  caches are counterproductive on the 8 GB nodes.

## State transfer — batch prefill to single decoder (2026-12-20)

Added full-state snapshot/restore for GDP, local DCP sparse KV, replicated
sparse KV and indexer keys, and an import path into `Mistral5NanoModel`.

Verified:

- Short request: batch prefill → state export/import → single decoder ran
  coherently; decode **4.95 tok/s** (single-only 6.02, batch decoder 4.14).
- 2,415-token request crossing position 2,048: prefill **11.15 tok/s**,
  state transfer completed, decoded one token without error.
- Peak swap reached ~6 GB during the 2,415-token dual-model run; clearing the
  batch expert cache after export did not reduce memory enough.
- Both models remain resident (batch prefill model + single decode model). The
  decode remains below the single-only 6.02 because of that dual residency;
  releasing the batch model or avoiding dual residency is the next memory and
  decode task.

State transfer is correct enough to continue, but decode at the 11k context and
token parity still need explicit validation.

## Per-request state/cache reset (2026-12-20)

Tried resetting the batch model immediately after state export and clearing the
decoder's 64-slot cache at request boundaries. Short decode remained **4.86
tok/s**; swap stayed ~2.2 GB. The cost is dual model residency itself, not stale
cache contents. Releasing the batch model before constructing/running the
single decoder is the remaining memory/decode step.

## Releasing the batch model before decode (2026-12-20)

The batch path now constructs the prefill model per request, exports full
state, drops the prefill model, constructs the single decoder, imports state,
and decodes. Measured on the short request:

- Decode improved from **4.86 to 5.36 tok/s**.
- Swap settled at **~0.49 GB** instead of ~2.2 GB.
- The base single decoder measured 6.02 tok/s; the remaining difference is
  per-request construction/transfer overhead and the short 32-token window.
- Model construction now happens outside `prefill_tok_per_sec`; TTFT must
  include it, especially for short prompts.

## Long-context decode baseline (2026-12-20)

Batch prefill + full-state transfer + single decoder, 2,415 synthetic prompt
tokens, 8 generated tokens:

- Prefill: **10.59 tok/s**
- Decode: **4.60 tok/s**
- Peak swap: ~5 GB; settled ~0.5 GB

This is the first long-context decode measurement. It is worse than the
short-context single decode (6.02 tok/s) and far from the 9–11 target. The
long-context DCP sparse decode path is now the dominant gap. The exact 11k
owner prompt and parity validation remain open.

## Decode trace and cache-1 result (2026-12-20)

Decode trace at 2,415-token context, 8 tokens (single decoder after transfer):

- `block.total`: 1.504 s
- `block.ffn`: 0.940 s
- `block.mixer`: 0.409 s
- `block.fetch_wait`: 0.722 s
- `expert.background`: 0.954 s
- `block.allreduce_ffn`: 0.279 s

FFN/expert I/O, not the DCP attention itself, is the dominant long-context
decode cost. A 1-slot decode expert cache (the historical decode-12 setup)
measured **7.68 tok/s sustained over 256 tokens** with ~0.55 GB swap, versus
6.02 tok/s with the default 64-slot cache. Cache-1 plus mmap weights did not
improve further. The 9–11 decode target remains open; next work must reduce
expert wait / FFN time.

## Decode cache and prefetch sweep (2026-12-20)

Sustained 256-token short-prompt decode, batch prefill → state transfer →
single decoder:

| Decode cache | Workers/sorted | Decode |
|---:|---|---:|
| 1 | 8 / sorted | **7.88 tok/s** |
| 2 | 8 / sorted | 7.55 tok/s |

Cache-1 with 8 prefetch workers and sorted reads is the best measured decode
configuration. The 9–11 target remains open; the decode trace points at
expert/FFN wait rather than the sampler.

## 1,024-position prefill test (2026-12-20)

- First 1,024-token chunk: **13.38 tok/s**
- Final 2,415-token rate: **11.60 tok/s** (slower than 256-position 11.90)
- Swap grew to ~3.8 GB by the second chunk

The larger chunk's first-chunk speed does not survive the memory pressure;
256 positions remains the best measured prefill setting. The exact 11k prompt
and parity validation remain open.

## Long-context decode with cache-1 (2026-12-20)

2,415-token prompt, 8 decoded tokens, cache-1 + 8 workers + sorted reads:

- Prefill: **9.10 tok/s** in this run (swap pressure; earlier 10.59–11.15)
- Decode: **6.48 tok/s** (up from 4.60 with cache-64)
- Swap settled ~0.5 GB; peak reached ~3.5 GB

Cache-1 improves long-context decode materially but remains below 9–11. The
same run shows prefill variability under memory pressure.

## Standalone decode comparison (2026-12-20)

Four-rank `run-mistral`, canonical 26-token prompt, 64 tokens, cache-1,
greedy, 8 workers/sorted:

- Decode: **6.69 tok/s**
- Prefill: 6.24 tok/s
- Max resident: ~1.85 GB

The server path (`7.88 tok/s` sustained with cache-1) is therefore faster than
the standalone run-mistral setup, and the historical 9.6 tok/s result is not
reproduced by the current code/state. The remaining decode gap is model
execution (expert/FFN wait), not server/state-transfer overhead.

## Mmap expert records — rejected (2026-12-20)

An opt-in `MISTRAL5NANO_MMAP_EXPERTS=1` path mapped the 12 GB expert file
and returned zero-copy Data slices. It caused heavy swap pressure: short
decode fell to **1.31 tok/s**, prefill to **1.00 tok/s**, and a 256-token
request timed out after 110 tokens. The path stays opt-in/off and is not a
production candidate. Pooled-buffer pread remains the decode path.

## Prefetch worker count (2026-12-20)

- 8 workers: **7.88 tok/s** (best)
- 10 workers: 7.15 tok/s
- 16 workers: 7.68 tok/s

Eight workers remains the optimum for the single-token decoder.

## Ticket sync and default-config verification (2026-12-20)

- Ticket-buffer sync (`TTDD_TICKET_SYNC=1`): 7.06 tok/s, no gain; disabled.
- Promoted the best measured decode settings to defaults: decode cache-1,
  8 prefetch workers, sorted expert reads, 8 union workers.
- With the new defaults and no explicit decode env, two 256-token runs
  measured 7.06 and 7.08 tok/s. The earlier 7.88 tok/s result therefore sits
  at the optimistic end of a ~7.1–7.9 tok/s observed range, not a stable
  baseline. The 9–11 target remains open.

## Union worker count for prefill (2026-12-20)

- 8 union workers: **11.90 tok/s** (best, 2,415-token prompt)
- 32 union workers: 9.15 tok/s

Eight remains the best union-worker setting; 32 is not a prefill win.
