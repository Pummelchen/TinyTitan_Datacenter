# Mistral 5 Nano — reaching 12 decode tok/s: timing study and 120-idea triage

Date: 2026-12-19

Scope: Mistral 5 Nano four-rank TTDD decode on the canonical prompt
`"difference swift vs c++ in detail in 10 chapters"`. This is a research and
triage document, not a claim that 12 tok/s is implemented. Measurements were
taken on node1–node4 with TTDD paused, at the verified baseline source plus the
reasoning-effort CLI option and the new read/MTLIO benchmark tests. The current
`ttdd` binary at measurement time was
`02b724137302a115ac154992c18e656b6c2ef90e574e0aeb3979d8f0c870b823` for the
baseline and worker runs, and
`ae87519c2f0eb9f84559486baf8045e1738a5848bbadddbb33e72e656b66711d` for the
env-gated ring-timing build.

## Executive answer

The ring is still material, but it is not the only remaining cost. Direct ring
instrumentation and the fixed-phase timings show:

- fixed 40-block execution: **68.02 ms/token**
- final readout + LM head: **~4.46 ms/token**
- fixed compute total: **~72.5 ms/token**
- physical four-rank steady state: **~104.0 ms/token**
- measured ring collective wall time: **~14.0 ms/token** (ordinary collectives
  only, excluding sparse-query gather paths)
- estimated pure network ring time: **~10 ms/token**; the additional ~4 ms is
  peer wait/skew
- residual expert I/O + scheduling after fixed compute and ring wall:
  **~17.5 ms/token**

The target of 12 tok/s requires **83.3 ms/token**, so the current gap is
**~20.7 ms/token**. The earlier local-no-ring comparison is confounded by
page-cache warming and cache-slot differences; it must not be read as a direct
ring measurement.

With fixed compute at 72.5 ms, only **~10.8 ms/token** remains for ring plus
expert I/O at 12 tok/s. If ring pure network is ~10 ms and expert I/O can be
hidden, fixed+ring is ~82.5 ms, leaving only ~0.8 ms for exposed I/O and skew.
If the 14 ms collective wall is serialized, fixed+ring alone is ~86.5 ms and
cannot reach 12 without also reducing fixed or ring work. The target is
therefore a **joint ring + expert-I/O** campaign, not an I/O-only or ring-only
campaign.

## Fresh timing data

### Physical and local baselines (2026-12-19)

| Measurement | Result |
|---|---:|
| Physical prefill | 3.4445 s |
| Physical decode | 9.613 tok/s |
| Physical decode wall time for 64 tokens | 6.6577 s |
| Physical per generated token | ~104.0 ms |
| Expert cache hits / misses | 118 / 24,802 |
| Peak resident memory | 2,324,824,064 B |
| Local no-ring extra, cache slots 16, 62 forwards | 6.3415 s |
| Local no-ring average per forward | ~102.3 ms |
| Physical minus local | ~1.7 ms/token |
| Fixed-schedule second token | ~0.070 s |
| Physical ring-profile run | 9.911 tok/s |
| Ring profile: 26 prompt + 64 decode passes | 1.2599 s collective wall |
| Ring profile: ordinary allreduces | 6,472 calls / 87.0 MB payload |

The 9.61 tok/s figure is one fresh run in the observed 9.61–10.07 tok/s band.
Use paired runs for any candidate claiming a small improvement.

The physical-minus-local difference is not a ring measurement: local uses
cache-16 without prompt prefill, while the physical run uses cache-1 with a
warmed page cache. The direct ring profile below is authoritative.

### Direct ring collective profile

The env-gated `MISTRAL5NANO_PROFILE_RING=1` run measured ordinary allreduce wall
time over the whole process (26 prompt tokens plus 64 decode passes):

| Phase | Calls | Wall time | Bytes | Per call |
|---|---:|---:|---:|---:|
| Attention phase | 3,624 | 0.6566 s | 44,838,912 B | ~0.181 ms |
| FFN phase | 2,848 | 0.6033 s | 42,651,648 B | ~0.212 ms |
| **Total** | **6,472** | **1.2599 s** | **87,490,560 B** | **~0.195 ms** |

That is approximately **72 ordinary allreduces per token** and **~14.0 ms/token**
of collective wall time. The earlier ~10 ms estimate corresponds to the pure
network part (~0.14 ms/call); the measured 0.195 ms average includes peer wait
and scheduling skew. Rank 1 measured 0.6808 s attention + 0.6245 s FFN, within
~4% of rank 0. Sparse-query gather collectives are outside this timer, so the
total ring exposure is at least this large.

### 40-block fixed breakdown

Measured by the fixed-expert block timing test:

| Block class | Count | Total ms | Average ms/block |
|---|---:|---:|---:|
| MoE blocks | 28 | 57.116 | 2.040 |
| dense-FFN blocks | 4 | 5.257 | 1.314 |
| no-FFN blocks | 8 | 5.649 | 0.706 |
| **All blocks** | **40** | **68.022** | **1.701** |

Add the measured LM-head path (old 4.463 ms; fused 4.850 ms; the production path
uses the old GEMV at ~4.46 ms) and fixed compute is **~72.5 ms/token**.

### Per-component evidence

| Component | Measured |
|---|---:|
| GDP mixer read | 0.027 ms |
| GDP attention body | 0.688 ms |
| GDP mixer write | 0.022 ms |
| GDP block component sum | 0.737 ms |
| MoE route | 0.323 ms |
| MoE down projection | 0.175 ms |
| Shared FFN | 0.316 ms |
| Routed experts block | 0.816 ms |
| MoE finish | 0.208 ms |
| MoE combined FFN | 1.332 ms |
| Expert kernel, distinct records | 0.583 ms |
| Expert kernel, same records | 0.516 ms |
| LM head old | 4.463 ms |
| LM head fused variant | 4.850 ms |

MoE FFN block components overlap, so the listed route/down/shared/experts/finish
times do not add to the measured combined time.

### Expert-record I/O measurements

| Measurement | Result |
|---|---:|
| 280 records, sequential, first pass | 197.49 ms |
| 280 records, parallel host pread, warm | 9.33 ms |
| 280 records, MTLIO one command, warm | 17.92 ms |
| 280 records, MTLIO 28 per-block commands, warm | 21.11 ms |
| 4 prefetch workers, physical decode | 9.613 tok/s |
| 8 prefetch workers, physical decode | 9.713 tok/s |
| 16 prefetch workers, physical decode | 9.691 tok/s |
| CPU-only full LM head, 8 workers | 12.6 ms |
| CPU/GPU split LM head | regressed to 0.211 s/token |

The sequential cold 280-record test is the key I/O number: one token's expert
working set is approximately **197 ms cold**, far above the 104 ms token budget.
The live model hides most of that by overlapping reads and reusing page cache,
but still exposes roughly **17.5 ms/token** after subtracting fixed compute and
ring wall. MTLIO is not faster than the warm parallel host path for bulk random
records; its earlier apparent advantage came from timing 10 records with strong
locality/page-cache hits.

### Budget to 12 tok/s

| Budget line | Current | At 12 tok/s |
|---|---:|---:|
| Target token time | 104.0 ms | 83.33 ms |
| Fixed blocks + LM head | 72.5 ms | 72.5 ms |
| Ring collective wall | ~14.0 ms | must be reduced/overlapped |
| Residual expert I/O + scheduling | ~17.5 ms | must be reduced/overlapped |
| Ring + I/O allowance | 31.5 ms | ~10.8 ms |

Consequences:

- Eliminating all expert I/O while leaving fixed compute and the 14 ms ring wall
  unchanged would give ~86.5 ms/token, or about **11.56 tok/s** — still short.
- Even with pure-network-only 10 ms ring and zero exposed I/O, fixed+ring is
  ~82.5 ms, only ~12.1 tok/s with no room for skew.
- Worker-count increases alone moved the result by only ~0.1 tok/s.
- A fixed-compute-only campaign would need to remove ~20.7 ms (29%) from a
  memory-bandwidth-bound 72.5 ms path.
- A ring-only campaign is insufficient: removing the ring entirely while
  leaving the residual I/O would give ~90 ms/token, or ~11.1 tok/s.
- Reaching 12 therefore needs **both** expert-I/O reduction/hiding and
  ring/skew reduction or overlap, or a fixed-compute reduction in addition.

## Tested and eliminated

| Area | Test | Result |
|---|---|---|
| Private experts | MTLIO private expert kernel | 0.585 ms vs 0.641 ms shared kernel; load 10 records 0.746 ms |
| Private experts | Staging/blit private paths | 0.198–0.295 s/token local; regressed |
| Expert cache | Cache 512 slots, paired | baseline 9.83/9.94 vs 9.45/9.55 tok/s; rejected |
| Expert cache | Cache 128 slots, paired | baseline 10.07/10.05 vs 10.05/10.09; neutral |
| Host I/O | Whole-file mmap and mmap+touch | Regressed; touched path ~0.392 s/token |
| Host I/O | `F_NOCACHE` bypass | Rejected |
| Expert kernel | Same vs distinct records | 0.516 vs 0.583 ms; not record-read limited |
| Expert kernel | Coalesced shader | No gain |
| Failure | Background/third-queue gate routing | Fixed compute improved, real local timing regressed |
| MoE reduction | Split routed/shared allreduce | Fixed compute 0.0672 s/token, real 64-token path regressed to 8.25 s |
| LM head | CPU/GPU row split | CPU alone 12.6 ms; split regressed to 0.211 s/token |
| LM head | CPU-only | 12.6 ms vs ~4.46 ms GPU |
| LM head | Fused variant | 4.850 ms vs 4.463 ms old; old kept |
| Prefetch | 4/8/16 workers, current physical | 9.613 / 9.713 / 9.691 tok/s; noise-level |
| MTLIO | 280-record bulk random benchmark | 17.92 ms single command; slower than 9.33 ms warm pread |
| Ring wire | FP16 wire | Implemented and qualified; one known token difference at index 21 |
| ANE | Batch-1 linear | Core ML assigns batch-1 to CPU; batch-16 uses ANE usefully |
| MTP | Native MTP | Project-dropped; K=1/K=2/K=3 all slower than K=0 |

## 120 reasonable ideas

Status legend:

- **Tested** — measured during this campaign.
- **Untested** — reasonable but not measured.
- **Rejected** — measured negative or already excluded.
- **Quality-gated** — only possible by changing model output/precision.

The right-hand bound is an isolated upper bound, not additive across rows. Most
ideas touch the same ~17.5 ms expert-I/O pool, the same ~14 ms ring/skew pool,
or the same fixed-compute path.

### A. Expert I/O, storage, and prefetch — E01–E25

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| E01 | Increase prefetch workers beyond 4 | 30 ms | Tested 4/8/16: 9.613/9.713/9.691 tok/s |
| E02 | Bulk MTLIO for all 280 records | 20 ms | Tested: 17.92 ms vs 9.33 ms warm pread |
| E03 | Per-block MTLIO commands | 20 ms | Tested: 21.11 ms |
| E04 | Direct MTLIO into private expert tiles | 10 ms | Kernel win only; load dominates in microtest |
| E05 | Integrate async MTLIO into background expert thread with GPU event handoff | 20 ms | Untested; only microkernel/load pieces exist |
| E06 | Private expert-slot cache fed by MTLIO | 20 ms | Untested as a complete read+compute pipeline |
| E07 | Slot cache 512 records | 5 ms | Rejected by paired A/B |
| E08 | Slot cache 128 records | 5 ms | Neutral by paired A/B |
| E09 | Persistent (cross-request) host expert cache | 30 ms | Untested; current caches are process/run-local |
| E10 | Persistent OS page-cache warming of a hot expert set | 30 ms | Untested; cold first pass is ~197 ms/token-set |
| E11 | Preload all experts used by a calibration prompt at server start | 25 ms | Untested; may help later requests, not cold benchmark |
| E12 | Per-block dedicated I/O queues/threads | 10 ms | Untested |
| E13 | `preadv`/coalesced reads across multiple records | 10 ms | Untested |
| E14 | Sort the ten expert IDs by physical file offset before reads | 5 ms | Untested; reduces seek/coalescing overhead |
| E15 | Coalesce adjacent expert records into one larger read | 5 ms | Untested |
| E16 | `posix_fadvise(WILLNEED)` for predicted/current records | 5 ms | Untested; most likely hides only part of pread |
| E17 | Controlled cold vs warm page-cache measurement | diagnostic | Partially measured; needed to separate cache from storage |
| E18 | `mlock`/wired memory for cached expert pages | 10 ms | Untested |
| E19 | Huge-page/page-size tuning for expert cache | 5 ms | Untested on macOS; page-size constraints apply |
| E20 | Read-only compressed expert arena with CPU decode | 10 ms | Untested; MXFP4 nibbles are close to random |
| E21 | Reduce package alignment/padding overhead per record | 2 ms | Untested; record is already 816 KiB |
| E22 | Memory-map only the hot expert file ranges | 5 ms | mmap whole-file rejected; selective mapping untested |
| E23 | Separate I/O pools for cold misses and hot hits | 5 ms | Untested |
| E24 | Adaptive prefetch depth per block/token | 5 ms | Untested |
| E25 | Reduce first-touch disk traffic by warming the next prompt's likely continuation experts | 20 ms | Untested; requires future-token prediction or repeated-request cache |

**Expert-I/O conclusion:** expert I/O has the largest single headroom
(~17.5 ms plus ring skew), but it cannot deliver 12 by itself while the 14 ms
collective wall remains. Worker count, MTLIO bulk speed, slot caches, mmap, and
`F_NOCACHE` do not currently reduce the cold-expert tax.

### B. Expert kernel and dataflow — K01–K15

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| K01 | Private expert tiles | 5 ms | Kernel 0.585 vs 0.641 ms; aggregate load unresolved |
| K02 | Staging/blit private buffers | 10 ms | Regressed to 0.198–0.295 s/token |
| K03 | Cached private tiles | 10 ms | Regressed in prior implementation |
| K04 | Coalesced expert shader | 5 ms | Tested no gain |
| K05 | Persistent expert scratch buffers | 3 ms | Implemented earlier; keep |
| K06 | Fuse W1+W2 into one dispatch | 3 ms | Untested |
| K07 | Pipeline W2 of expert i with W1 of expert i+1 | 5 ms | Untested |
| K08 | Stream expert compute as each record arrives | 10 ms | Untested; natural match to async reads |
| K09 | Execute only ready experts first (ready-queue scheduling) | 5 ms | Untested |
| K10 | Split top-10 into two compute batches on separate queues | 5 ms | Untested |
| K11 | Prepack expert records for the GPU access pattern at conversion time | 3 ms | Untested; larger/changed package |
| K12 | Reduce Metal command-buffer count across top-10 experts | 3 ms | Untested |
| K13 | Indirect command buffers / persistent kernel for repeated expert shapes | 3 ms | Untested |
| K14 | Replace completion waits with shared-event waits | 3 ms | Partially explored; ticket sync reverted elsewhere |
| K15 | Reduce per-expert output reduction/atomics | 3 ms | Split-Reduction variants regressed or neutral |

### C. MoE scheduling and overlap — M01–M15

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| M01 | Run routed experts in the background | 10 ms | Already in baseline |
| M02 | Third queue / down-before-gate scheduling | 5 ms | Implemented; mixed/regressive in local64 |
| M03 | Background gate route | 5 ms | Tested; real local timing regressed |
| M04 | Split routed and shared allreduces and overlap finish | 10 ms | Fixed compute improved; real path regressed to 8.25 s |
| M05 | Overlap shared FFN with routed experts | 5 ms | Already in baseline |
| M06 | Overlap expert fetch with attention | 20 ms | Already in baseline; ~17.5 ms residual I/O plus skew remains |
| M07 | Start fetch of previous token's expert IDs before gate | 5 ms | Untested; cache16 already holds prior IDs often |
| M08 | Two compute queues for top-10 halves | 5 ms | Untested |
| M09 | Execute shared FFN on CPU concurrently with GPU experts | 5 ms | Untested; unified-memory bandwidth contention |
| M10 | Start routed norm/up before shared completion | 5 ms | Tested variant; real timing regressed |
| M11 | Run finish norm/up on CPU | 3 ms | Untested |
| M12 | Fuse down projection with gate dispatch | 3 ms | Tested/background arrangement did not improve real decode |
| M13 | Persistent per-block scratch reuse | 2 ms | Implemented earlier |
| M14 | CPU gate routing | 5 ms | Tested; rejected on unified-memory bandwidth |
| M15 | Move router top-k/reduction to GPU or fuse with gate | 3 ms | Partially fused; further fusion untested |

### D. Ring, collectives, and transport — R01–R12

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| R01 | Per-collective physical instrumentation | diagnostic | Measured 6,472 calls / 1.2599 s over 90 token passes = ~14 ms/token collective wall |
| R02 | Split routed/shared reductions for overlap | 5 ms | Tested; regressed to 8.25 s |
| R03 | FP16 ring wire | 2 ms | Implemented and qualified |
| R04 | BF16 ring wire | 1 ms | Untested |
| R05 | FP8/int8 ring wire | 2 ms | Quality-gated |
| R06 | Lossless payload compression on ring | 2 ms | Untested; payload likely poorly compressible |
| R07 | allgather + local sum instead of allreduce | 2 ms | Untested on Mistral |
| R08 | Reduce-scatter + allgather topology | 2 ms | Untested |
| R09 | Combine embedding allreduce with another collective | 1 ms | Untested |
| R10 | Broadcast embedding from owner rank instead of allreduce | 1 ms | Untested |
| R11 | More ring slots / double-buffered payloads | 1 ms | Untested |
| R12 | Pin ring threads / avoid scheduler migration | 2 ms | Prior pinning experiments negative; retest only with instrumentation |

**Ring conclusion:** ordinary ring collectives cost ~14 ms/token of wall time.
The ~10 ms pure-network estimate plus ~4 ms of peer wait/skew is material.
Ring work must contribute alongside expert-I/O work; eliminating all I/O while
leaving the 14 ms ring wall still tops out near 11.56 tok/s.

### E. Attention, GDP, and sparse mixers — A01–A12

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| A01 | Fuse GDP projections | 5 ms | Implemented; part of baseline |
| A02 | CPU offload of GDP small projections (gate/decay/beta) | 3 ms | Untested; unified memory and two-command cost |
| A03 | ANE GDP projections, batch 1 | 5 ms | Tested; Core ML puts batch-1 on CPU |
| A04 | Private copies of GDP weights | 5 ms | Untested |
| A05 | Fuse GDP convolution/delta/norm stages | 5 ms | Untested |
| A06 | Prepack GDP weight layout | 3 ms | Untested |
| A07 | simdgroup-matrix / matrix-unit style attention kernels | 10 ms | Untested |
| A08 | Keep sparse KV/indexer data in private/register-friendly buffers | 5 ms | Untested |
| A09 | Fuse attention output projection with allreduce | 3 ms | Untested |
| A10 | Merge adjacent attention commands into fewer command buffers | 2 ms | Untested |
| A11 | Further skip work for short replicated-KV sparse attention | 5 ms | Untested; current ≤2048 path already optimized |
| A12 | Private copies of attention/LM weights | 5 ms | Untested; duplicate memory cost |

### F. LM head, final readout, and argmax — L01–L08

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| L01 | CPU/GPU split LM head | 5 ms | Tested; regressed to 0.211 s/token |
| L02 | CPU-only LM head | 5 ms | Tested 12.6 ms vs 4.46 ms GPU |
| L03 | ANE LM head batch 1 | 5 ms | Tested; batch-1 CPU-preferred |
| L04 | ANE batch-16 LM head | 2 ms | Useful only for batched prefill/speculation |
| L05 | Fused LM-head variant | 2 ms | Tested 4.850 vs 4.463 ms old; old kept |
| L06 | Fuse final readout and LM-head commands | 2 ms | Current path is already one command in baseline |
| L07 | Private LM-head weight copy | 3 ms | Untested |
| L08 | Stream logits/argmax or compute argmax on device | 3 ms | Untested; current allGather is small |

### G. CPU, ANE, and heterogeneous compute — H01–H08

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| H01 | CPU LM head | 5 ms | Tested negative due unified-memory bandwidth |
| H02 | CPU gate routing | 5 ms | Tested negative |
| H03 | CPU shared FFN | 5 ms | Untested |
| H04 | CPU GDP projections | 5 ms | Untested |
| H05 | ANE batch-1 linear | 5 ms | Core ML CPU-preferred |
| H06 | ANE batch-16 prefill/expert batches | 10 ms prefill | Untested for decode; only batched work benefits |
| H07 | ANE for multi-token/speculative verification | 10 ms | Untested; depends on a speculative path |
| H08 | BLAS/Accelerate CPU GEMV for small shapes | 2 ms | Untested except LM head |

### H. Memory, buffers, and allocation — B01–B10

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| B01 | Per-block Data cache | 5 ms | Tested; microbenchmark overhead only 17 µs/280 hits |
| B02 | Global preallocated Metal-slot cache | 10 ms | Tested; neutral/regressive under paired A/B |
| B03 | Persistent scratch/output buffers | 3 ms | Implemented earlier |
| B04 | Private staging buffers | 10 ms | Tested; regressed |
| B05 | Preallocated MTLIO private buffers | 5 ms | Tested for kernel/load micro; not full pipeline |
| B06 | Triple-buffer expert slots | 5 ms | Untested |
| B07 | Fixed-size buffer pool with no per-token Data allocations | 2 ms | Partially tested; allocation cost small |
| B08 | Page-aligned shared weights (current) | 2 ms | Implemented; CPU/GPU share bandwidth |
| B09 | `mlock`/wired memory for hot experts | 5 ms | Untested |
| B10 | Memory-pressure/swap audit during long decode | diagnostic | Current peak 2.32 GB; no swap observed at 64 tokens |

### I. Algorithmic and speculative options — S01–S08

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| S01 | Native MTP | 20+ ms | Project-dropped; K=1/K=2/K=3 all slower than K=0 |
| S02 | N-gram/prompt-lookup speculative decode | 10 ms | Untested; acceptance unknown for this prompt |
| S03 | Small drafted model / draft head | 20 ms | Untested; no draft model is installed |
| S04 | Early-exit layers | 20 ms | Quality-gated |
| S05 | Reduce top-k from 10 | 10 ms | Quality-gated |
| S06 | Expert pruning/routing bias | 20 ms | Quality-gated |
| S07 | Layer skipping / reduced depth | 20 ms | Quality-gated |
| S08 | Multi-request batching / continuous batching | throughput only | Untested; single-stream decode is the current metric |

### J. System, profiling, and measurement — T01–T07

| # | Idea | Bound | Status / evidence |
|---|---|---:|---|
| T01 | GPU clock/power/thermal monitoring | diagnostic | Untested |
| T02 | App Nap/CPU QoS/background prevention | 2 ms | Untested |
| T03 | CPU thread pinning for prefetch/ring | 2 ms | Prior pinning tests negative |
| T04 | Per-token/per-block trace with phase timestamps | diagnostic | Untested; needed to separate disk, page cache, ring, and GPU stalls |
| T05 | Controlled warm vs cold page-cache benchmark | diagnostic | Partially measured; first pass 197 ms/280 records |
| T06 | Fan/thermal soak before timed run | 2 ms | Untested |
| T07 | Metal GPU counters for bandwidth/stall proof | diagnostic | Untested |

## Highest-value untested ideas, ranked

1. **Instrument the joint I/O + ring critical path per block and per token
   (T04, R01).** The direct ring profile now shows ~14 ms/token of collective
   wall time, while subtractive accounting shows ~17.5 ms of remaining I/O and
   scheduling. The next trace must timestamp gate-ready, record-ready, expert
   start/end, attention end, allreduce start/end, and next-block start for every
   block, and reset at the decode boundary so prefill is excluded. Without that,
   I/O skew and true network time cannot be separated.
2. **Reduce ring/skew and overlap ring with expert work (R04, R05, R06, R08,
   R09, R10).** A BF16 ring payload is an easy untested reduction (~2 ms upper
   bound); FP8 is quality-gated. The larger opportunity is collective count,
   embedding broadcast instead of allreduce, and moving independent work under
   an allreduce. The 14 ms wall must fall because zero-I/O + 14 ms ring still
   tops out at ~11.56 tok/s.
3. **Characterize and reduce cold expert working-set reads (E09, E10, E17,
   T05).** The same 280-record set costs 197.5 ms cold and 9.3 ms warm. The
   current run still exposes ~17.5 ms/token plus skew. Split storage time,
   copy time, and scheduler waiting before changing the read mechanism.
4. **Persistent cross-request expert cache/page-cache warming (E09–E11).**
   A server that survives requests can keep the hot expert working set resident;
   the current per-process caches do not demonstrate a cross-request win.
5. **Integrated async MTLIO into the background expert path (E05/E06).**
   Bulk MTLIO is slower than warm pread (17.9 vs 9.3 ms), so it is only worth
   pursuing as an asynchronous/private-slot pipeline that hides behind attention
   and removes CPU copy work. Do not spend more time on the synchronous version.
6. **Sorted/coalesced/`preadv` record reads and dedicated per-block I/O queues
   (E12–E15).** These attack the random 816 KiB record access pattern with low
   implementation risk and are untested.
7. **Per-block expert-ready streaming and input-ready scheduling (K07–K09).**
   Start compute as records arrive instead of waiting for the whole top-10 set.
8. **Private copies of the hot fixed weights (A04/A12/L07).** The expert kernel
   was ~9% faster private; the LM head and GDP weights have not been tested in
   private buffers. The cost is duplicate memory and copy/load setup.
9. **Larger expert buffers only if they solve the cold-read problem (B06).**
   More slots did not help; triple buffering/preallocation is useful once reads
   are asynchronous.

## Recommended experiment sequence

| Step | Experiment | Cost | Success criterion |
|---|---|---:|---|
| 1 | Decode-only per-block trace: gate, record-ready, expert start/end, attention end, allreduce start/end | Low | Attribute the ~31.5 ms non-fixed time to I/O, skew, and network |
| 2 | Ring-only vs I/O-only controlled runs at the same cache state | Low | Separate the ~14 ms ring wall from the ~17.5 ms residual I/O |
| 3 | R04 BF16 ring wire and R10 embedding broadcast | Medium | Save at least ~1 ms/token; verify exact output |
| 4 | Cold vs warm expert-set controlled rerun | Low | Quantify page-cache vs NVMe contribution |
| 5 | E09 persistent cache across two requests | Medium | Second request shows large hit-rate gain |
| 6 | E14/E15 sorted/coalesced reads | Medium | Reduce record-ready latency |
| 7 | E05 async MTLIO + private slots | High | Hide load behind attention and beat 4-worker pread |
| 8 | K07–K09 stream-ready expert execution | High | Remove all-top-10 wait |
| 9 | A04/A12/L07 private fixed-weight copies | Medium | >0.3 tok/s net |
| 10 | S02 n-gram speculative decode (separate track) | High | Exact-token verify acceptance > ~25% |

## Bottom line

The 12 tok/s gap is a **joint ~20.7 ms/token ring + expert-I/O gap**. Current
fixed compute is ~72.5 ms/token, measured ring collective wall is ~14 ms/token
(about 10 ms pure network plus 4 ms wait/skew), and residual expert I/O plus
scheduling is ~17.5 ms/token. Zero-I/O with the 14 ms ring wall reaches only
~11.56 tok/s; zero ring with the residual I/O reaches only ~11.1 tok/s. Raising
worker count to 8 or 16 produced only 9.61→9.71 tok/s. Bulk MTLIO is slower than
warm parallel host reads. The current cache hierarchy reduces repeats but not
the first reads of the ~2.6 GB unique expert working set generated over a
64-token answer.

If neither the ring exposure nor the cold expert set can be reduced or hidden,
12 tok/s is not reachable on this hardware without reducing work — fewer
experts, lower precision, shorter context/answer, or a draft/speculative
scheme. A persistent server with a warm expert working set plus a smaller,
overlapped ring is the most promising quality-neutral path. The full 120-row
list above is the research backlog; these are ideas and measured constraints,
not implemented claims.
