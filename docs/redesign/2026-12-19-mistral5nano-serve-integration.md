# Mistral 5 Nano serve integration audit

## Findings

`ttdd serve` is currently a Qwen 3.8 Flash Next server:

- `ServeOptions` exposes `--packages`, Qwen tokenizer paths, Qwen cache/ANE
  options, `maxContextLength`, MTP draft K, and no Mistral package option.
- `ServeCommand.run` loads Qwen through `ProductionRuntime`, Qwen
  `QwenRawTokenizer`, Qwen chat formatting, Qwen control frames, and Qwen
  prefill/decoder paths.
- There is no Mistral request-distribution, cancellation, streaming,
  sampling, or tokenizer integration in `serve`.

## Batch64 decode constraint

The batch64 target is a known-multi-token batch engine. It processes 8-token
chunks per sequence block-major. The 8x8 serving benchmark is therefore a
**batched prompt/prefill or known-token verification** workload, not
autoregressive decode.

For concurrent autoregressive requests, each sequence supplies one new token
per step. Using batch64 for that would require a new kernel/layout that
processes **one token per independent sequence** (8 or 64 sequences) while
sharing MoE expert reads. The current batch8 attention kernels process 8
sequential positions from one sequence state, not 8 independent states at one
position. That independent-token batch path does not exist.

## Required architecture

1. **Mistral request/control protocol**: prompt broadcast to ranks 1-3,
   sampling/max-token parameters, cancellation, streaming tokens, request
   admission and shutdown. Qwen's control-frame path is Qwen-specific.
2. **Mistral serving runtime** inside rank 0 plus worker loops, with a real
   Mistral tokenizer and OpenAI prompt formatting.
3. **Independent-token decode batching**: batch attention/GDP/sparse/MoE over
   one token per active sequence, either for 8 or 64 sequences, with shared
   expert reads and per-sequence states.
4. **Scheduler**: prompt prefill packing, active-sequence admission, decode
   step batching, cancellation and completion.
5. **Production memory/swap qualification** for the resulting batch sizes.

Model-level per-sequence prefill is now available in
`Mistral5NanoBatch64Model.prefill(sequence:tokens:)`; prefill chunk batching
can use `forwardBatchedSequences` when 8 sequences each have an 8-token chunk.
No Mistral `ttdd serve` path or independent-token decode kernel exists yet.

## Independent one-token-per-sequence decode

Added `Mistral5NanoBatch64Model.forwardIndependentTokens(_:)`: each active
sequence advances one token per call with its own attention/GDP/sparse state;
FFN/MoE weight kernels and the shared expert cache are shared. It uses the
existing single-token attention path per sequence (no batch8 attention across
independent one-token states yet), plus the shared expert cache.

This is the first decode-capable serving path. It is not yet wired to HTTP and
does not yet have a batched independent-token attention/GDP/MoE kernel.

## Request control plane

Added `Mistral5NanoServeControl`: rank-0 request broadcast over the TB4 ring
all-gather. The header carries request ID, up to 8 prompt lengths, max tokens,
temperature, top-K, seed, EOS ID, and total prompt token count; prompts follow
in fixed-size all-gather chunks. A zero command shuts workers down. This is the
first Mistral-specific request-control component; no HTTP server loop yet.

Physical four-rank control check (`MISTRAL5NANO_SERVE_CONTROL_CHECK=1`)
broadcast two prompts `[[34,1073,2731],[14852,1376]]` with maxTokens 16,
temperature 0, seed 42, EOS 2. All four ranks received identical prompts and
parameters. This verifies the request broadcast/prompt-chunk path; the HTTP
server loop and worker generate loop are still not wired.

## Initial Mistral HTTP server (single request)

Added `ttdd serve --engine mistral`:

- Rank 0 hosts the OpenAI HTTP server and Mistral tokenizer.
- Ranks 1-3 wait on `Mistral5NanoServeControl` and run the same generation.
- Chat formatter carries messages through a private wire string into
  `Mistral5NanoTokenizer.encodeChat`; raw completions use tokenizer.encode.
- One active request at a time; batching/concurrency is not implemented yet.

Real physical request:
`POST /v1/chat/completions`, model `mistral-5-nano`, canonical prompt,
`max_tokens: 8`, `temperature: 0` returned:

- `prompt_tokens: 26`
- `completion_tokens: 8`
- finish_reason: `length`
- response content starts `I need respond to user: "`

The historical single-stream reference starts the same text. Server-vs-single
token-exact comparison, streaming checks, concurrent requests, batched prefill
through the batch64 target, and memory/swap qualification are still pending.

## Token exactness, streaming, and single-request memory

Server token trace (`MISTRAL_SERVE_TRACE_TOKENS=1`) for the canonical prompt,
max_tokens 8, temperature 0:

- served token IDs: `[34,1073,2731,14852,1376,3236,1058,1418]`
- single-stream reference token IDs: the same sequence, exact match
- prompt tokens: 26

Streaming (`stream: true`) returned 3 SSE delta events totaling exactly
`I need respond to user: "` (the same 8 tokens).

Single-request memory/swap on node1:

- swap before: 521.06 MB; swap after: 521.06 MB
- rank-0 `ttdd serve` resident memory: ~1.36 GB

These are single-request serving numbers. Concurrent/batched request scheduling
and batch64-prefill integration are still pending.

## Batched scheduler and concurrent HTTP requests

Added a rank-0 scheduler that queues concurrent HTTP requests, coalesces up to
8, and broadcasts per-sequence prompt/max-token/sampling fields through the
control plane. `generateBatch` uses batch64 target prefill for full 8-token
prompt chunks when all 8 sequences are active, then advances each sequence with
the independent-token decode path.

Real concurrent test: 8 simultaneous `/v1/chat/completions` requests, canonical
prompt, max_tokens 8, temperature 0:

- all 8 responses returned the same expected 8-token content
  `I need respond to user: "`
- wall time: **35.25 s**
- aggregate generated throughput: ~**1.82 tok/s**
- node1 swap usage after batch: **1.19 GB used** (from 521 MB); node1 rank-0
  RSS ~317 MB, node2 RSS ~510 MB

So the scheduler works and all concurrent responses are correct, but batched
serving is currently much slower than the 9.16 tok/s single-stream decode
reference and swap usage is not production-qualified. The dominant missing
piece is a true batched independent-token attention/GDP/MoE decode kernel;
current decode still uses the single-token attention path per sequence.

## Batched independent-token decode

Added `forwardIndependentOneToken` to the batch8 block executor: per-sequence
attention/GDP/sparse state is still independent, but FFN, dense/MoE kernels,
and the wide residual now batch across 8 sequences. Updated the batch64 model
to call it for one-token-per-sequence decode.

- full-model independent-decode exactness test: maxDiff 0, hiddenDiff 0
- 8 concurrent serving requests, canonical prompt, max_tokens 8, temperature 0:
  all 8 responses correct; wall time **34.31 s** (previous 35.25 s)
- aggregate generated throughput: ~**1.87 tok/s**
- after batch: node1 swap ~918 MB used, rank-0 RSS ~206 MB; node2 swap ~236 MB,
  rank-2 RSS ~399 MB

The wider batch path is exact but only marginally faster. Prompt prefill and
per-token attention/communication still dominate; serving is not yet
production-competitive with the 9.16 tok/s single-stream decode reference.

## Sustained rounds and cache/swap pressure

Made the serve expert-cache slot count and scheduler coalescing window
configurable (`MISTRAL5NANO_SERVE_CACHE_SLOTS`,
`MISTRAL5NANO_SERVE_BATCH_WINDOW_MS`). Token traces for every concurrent
request matched the single-stream reference IDs
`[34,1073,2731,14852,1376,3236,1058,1418]`.

Cache=128, 20 ms window, one 8-request batch (no prior requests):

- full n=8 batch
- wall 30.73 s; node1 swap 1.03 GB (stopped baseline 400 MB)

Cache=64, 20 ms window:

- first batch wall 27.42 s; node1 swap 970 MB
- two sustained batches wall 37.04 s and 38.90 s
- after sustained: node1 swap 1.84 GB used / 3.07 GB total (swap grew from
  2.05 GB); node2 913 MB / 2.05 GB, node3 928 MB / 2.05 GB, node4 887 MB /
  2.05 GB

So sustained concurrent serving is token-exact, but swap grows under repeated
batches and is not production-qualified. Cache size alone does not bound it;
the batch64 serving path still has unresolved memory retention/pressure and
decode throughput far below the 9.16 tok/s single-stream reference.

## Memory working-set analysis

`footprint` explains the swap growth; `ps` RSS is misleading because pages are
swapped.

Fresh cache=64 server, before any request:

- process footprint 3.03 GB
- Malloc Large 2.86 GB, IOAccelerator 72 MB
- node1 swap 362 MB

After batches (cache=64):

- process footprint 6.66 GB
- IOAccelerator 3.48 GB, Malloc Large 2.86 GB, Malloc Small 290 MB
- node2 footprint 6.56 GB (IOAccelerator 3.48 GB)

The retained expert cache itself is cleared per block; the jump is the lazy
Metal weight/workspace working set created by the first batched forward. The
production budget therefore needs roughly **6.7 GB process footprint per 8 GB
node** plus OS/other processes, which forces swap under sustained batches. This
is a hardware/working-set constraint, not a cache-clear leak. A zero-swap
production configuration needs a larger per-node RAM budget or a smaller
resident working set (for example mapped/evictable weights or fewer concurrent
sequences).

## Mapped weights and production memory budget

Added an opt-in `MISTRAL5NANO_MMAP_WEIGHTS=1` path for large tensor reads and
made it the default for `ttdd serve --engine mistral`, with the default serve
cache reduced to 64 slots. Mapped tensor pages are `MAP_PRIVATE` clean
file-backed pages instead of copied heap data.

Footprint results (cache=64):

- fresh mapped server: **1.12 GB** footprint, node1 swap 322 MB
- one 8-request batch: **3.46 GB** footprint, node1 swap 837 MB
- sustained batches: **4.74 GB** footprint, node1 swap ~1.10 GB; node2 footprint
  4.64 GB, node2 swap ~0.52 GB
- default configuration (no tuning env), one 8-request batch: wall 28.86 s,
  all 8 responses correct, footprint 3.46 GB, node1 swap 1.21 GB

Compared with copied weights (6.66 GB footprint), mapped weights remove about
1.9 GB of resident heap and substantially reduce swap pressure. A sustained
working set of ~4.7 GB per 8 GB node still produces swap under load, so the
verified production budget is: **~4.8 GB process footprint per node plus
temporary swap**; a zero-swap production deployment needs more RAM or a
smaller resident working set. This remains a production gap, not a completed
zero-swap qualification.

## Serving phase split

`MISTRAL_SERVE_TRACE_TIMING=1`, 8 concurrent requests, canonical prompt,
max_tokens 8, default mapped weights/cache=64:

- batch n=8, prompt positions 208, generated 64
- batch64 target prefill used: true
- **prefill 19.12 s** (10.9 prompt positions/s)
- **decode 8.23 s** (7.8 generated tok/s aggregate)
- total 27.35 s (10.2 prompt+generated positions/s)
- wall 27.41 s, all 8 responses correct

Prompt prefill now dominates the request; decode is within ~15% of the 9.16
tok/s single-stream decode baseline. Lowering the mmap threshold to 64 KB did
not change the footprint (fresh 1.11 GB, one-batch 3.45 GB, 967 MB residual
Malloc Large), so the remaining resident heap is not those small tensors.

## Serving integration attainment audit

1. **Real per-sequence prompt prefill** — implemented. Each sequence has its
   own attention/GDP/sparse state; batch64 target prefill runs for full 8-token
   prompt chunks when all 8 sequences are active, with single-token prefill for
   leftovers and smaller batches. Physical timing: 208 prompt positions in
   19.12 s (10.9 positions/s).
2. **Request scheduling and decoder-state ownership** — implemented. Rank 0
   coalesces concurrent HTTP requests into batches of up to 8, broadcasts
   prompts and per-sequence sampling/max-token fields, and all ranks run the
   same batch. Trace showed `MISTRAL_SERVE_BATCH n=8`.
3. **Token-exact validation against the single-stream reference** — verified on
   the physical four-rank ring. Single and concurrent requests both generated
   `[34,1073,2731,14852,1376,3236,1058,1418]`; full-model independent-decode
   test reported maxDiff 0 and hiddenDiff 0.
4. **Live sustained batched throughput and latency** — measured. Eight
   concurrent requests per round; all responses correct; sustained rounds and
   phase timing recorded. Decode phase: 64 tokens in 8.23 s (7.8 tok/s
   aggregate); total batch 27.35 s including 19.12 s prefill.
5. **Memory/swap budget for the shared-cache design** — measured. Expert cache
   clears per block; mapped weights cut fresh footprint to 1.11 GB, one-batch
   footprint to 3.45 GB, sustained footprint to ~4.74 GB per node. On 8 GB
   nodes sustained batches still use ~1.1 GB swap on node1 and ~0.5 GB on
   node2. The verified budget is ~4.8 GB process footprint per node plus
   temporary swap; zero-swap production requires more RAM or a smaller resident
   working set.

Remaining production gaps: prompt prefill dominates latency; generated
throughput is below the single-stream decode rate once prefill is included;
zero-swap is not achieved on 8 GB nodes; Mistral serving supports greedy /
temperature / top-k / seed sampling only, no tools or media; there is no
graceful cancel/shutdown protocol yet.

## Default serving path and explicit parallel opt-in

The two Mistral serving paths are now separate and labeled:

- **default**: `--engine mistral` runs the previous **single-stream peak**
  path (`sequenceCount=1`, single-token decode, one active request at a time).
  Startup prints `single-stream peak (default; previous path)`.
- **opt-in**: `--engine mistral --mistral-serving parallel-eight` runs the new
  **eight-parallel sessions** scheduler. Startup prints
  `eight-parallel sessions (new batch scheduler)`.

`--mistral-serving single-stream` is the explicit default spelling. Qwen
serving remains unchanged and does not use this switch.

Physical verification: the default path served the canonical prompt
(8 tokens, exact content, 26 prompt tokens) with the single-stream label; the
parallel path served the same request with the eight-parallel label.

## Default serve host

`ttdd serve` now defaults `--host` to node1's Tailscale address
`100.121.201.101` (`ServeOptions.defaultHost`). This applies to both Qwen and
Mistral serving; `--host` remains the explicit override. Verified by starting
Mistral serve with no `--host` and reaching
`http://100.121.201.101:8089/v1/models` from the MacBook.

## Fixed Mistral serving sampling

Mistral serving no longer honors client sampling overrides. The internal policy
is fixed to the recommended values:

- temperature = 1.0
- top_p = 1.0
- min_p = 0.005
- top_k = none (client top_k is ignored)
- only the request seed is carried through

The sampler now implements top-p and min-p. Requests with different sampling
values still succeed, but the overrides are ignored and logged as
`MISTRAL_SERVE_SAMPLING_FIXED requested ... enforced temp=1.0 topP=1.0
topK=nil minP=0.005`. Verified with a request sending
`temperature=0, top_p=0.5, top_k=5, min_p=0.5`: it returned normally and the
logged enforced policy was the fixed one.

## Monitor cost audit

The monitor pricing table was already implemented in `Sources/TTDDMonitor/TTDDUsage.swift`:

- Mistral uncached input $0.105 / 1M
- output $0.300 / 1M
- cache read $0.0125 / 1M
- cache write $0.105 / 1M
- model names containing `mistral` or `nemochonk` classify to Mistral Nano; everything else uses Qwen 3.8 rates

However, `ttdd serve --engine mistral` constructed its router without
`router.usageLedger`, so Mistral requests were not persisted and the monitor's
`COST MISTRAL NANO` line had no Mistral usage to bill. Fixed by attaching
`OpenAITokenUsageLedger(directory:)` using the same `TTDD_METRICS_DIR` or
`~/Downloads/TTDD/run` resolution as Qwen serving.

Verified on node1: a canonical Mistral request produced ledger sequence 203
with `model: "mistral-5-nano"`, 26 input tokens and 8 output tokens. At the
table rates this costs $0.00000513, so a two-decimal monitor display correctly
shows `$0.00` for that small request. Larger accumulations will show nonzero
Mistral cost; the monitor must read the node1 metrics directory (or be given
`TTDD_METRICS_DIR`).

## Monitor `r` reset key

Verified end to end:

- ran `ttdd-monitor` under a pty with real metrics and an isolated temp usage
  summary, pressed `r`; the monitor wrote
  `ttdd-usage-reset.request` to that temp directory (production directory
  untouched) and immediately displayed zeroed token/cost rows while pending
- on the live node1 server, created the same reset request in the production
  usage directory; within one summary tick the ledger went from 195 records to
  0, the request file was removed, and the monthly summary zeroed
- backed up the production ledger/summary before the test and restored the 195
  records, then restarted the Mistral server

`r` clears the shared rolling usage ledger, so both Qwen 3.8 and Mistral Nano
lines reset together.

## Live monitor metrics

Mistral serving now creates `TTDDLiveMetrics` on every rank and updates it with
request begin, per-token prefill progress, decode progress, and finish. The
monitor no longer reads a stale Qwen metrics file during Mistral work.

Verified with a 26-token prompt, 64 output tokens: rank-0 metrics moved from
idle to `prefill 0/26`, progressed through the prompt tokens, then reported
`decode` as tokens were emitted; the completed request wrote usage sequence
206. A subsequent long UI prompt reported `prefill 55/11191`, proving the
prefill state is visible for large prompts too.

Notes:

- SSD utilization can remain low because the Mellanox-less CPU weight set is
  mmap-backed and cached; expert reads are not a reliable proxy for prefill
  activity.
- Tokens/cost update only when a request finishes and writes the usage ledger;
  they remain zero during an in-flight long prefill.


## Model-aware monitor

`TTDDLiveMetrics` now records the active model ID. `ttdd-monitor` v63 reads it
from `ttdd-rank0.metrics.json` and renders `SERVING Mistral 5 Nano` (or
`SERVING Qwen 3.8`) in the title plus `[served]` on the active cost row. This is
local filesystem discovery from TTDD's own metrics, not a hardcoded model
guess. Verified with `model: "mistral-5-nano"`.


## Active-only monitor cost row

`ttdd-monitor` v64 shows only the cost row for the active served model when the
live metrics file reports one (for example `SERVING Mistral 5 Nano` with
`COST MISTRAL NANO (USD)  [served]`). When the served model changes, the row is
replaced automatically. The shared ledger still accumulates both models, and
the monitor falls back to both rows only when no model ID is available.


## Monitor layout v65

The title now uses a dot spacer after the build number:
`TTDD / CLUSTER MONITOR v65 · SERVING Mistral 5 Nano`. One blank row was added
above the node1 card line, shifting the node block down one line. The
active-only cost row behavior is unchanged.

## Idle worker lifetime

The Mistral control all-gather is only entered when rank 0 has a request, so
worker ranks sit in it while the HTTP server is idle. The original 300-second
transport timeout retired workers after five idle minutes; rank 0 then answered
`/v1/models` but any chat request blocked forever.

Fixed by raising the Mistral serve ring wait to 4,000,000 seconds (the
transport's practical maximum) so idle workers stay attached. Restarting all
four ranks recovered service: a 26-token prompt returned the exact 8-token
response and wrote usage sequence 207, and the long UI prompt then showed
`prefill 1/11191`. The Qwen port remains 8080 and paused; Mistral is 8089.

## Stop/cancel and long-context single path

The OpenAI server's client-disconnect watcher already calls
`OpenAIGenerationCancellation.cancel()`. Mistral now registers a cancel handler
that aborts the TB4 ring (`ring.abort()`), so an in-flight prefill stops instead
of continuing after the client presses Stop.

Verified: a streaming request disconnected 0.5 s into prefill; rank-0 metrics
stopped, the worker ranks logged the abort and exited, and the cluster watchdog
restarted all four ranks (06:40:16 to 06:40:27). Cancellation therefore
recovers through a coordinated cluster restart because the ring transport is
closed and has no reconnect path.

The default single-stream path also now uses `Mistral5NanoModel` (the
long-context block executor with DCP sparse attention) instead of
`Mistral5NanoBatch64Model`'s short-context `forwardSingle` path, which rejected
positions above 2048. A short request was verified on the switched path; the
11,191-token UI prompt should now pass the former 2048 position. Its prefill is
still slow (roughly 30+ minutes at the measured single-stream rate).
