# TTDD distributed Qwen 3.8 engine — proposed architecture

## Status

This is a clean-sheet design proposal, not implemented capability. TT means single-Mac TinyTitan; TTDD means TinyTitan Datacenter. The retired tree under `legacy/pre-redesign/` and TT are references only. No existing TTDD runtime architecture is carried forward by default.

## Objective

Run Qwen 3.8 Flash Next 125B-A6B on four Mac mini M2 8 GB nodes connected as a two-port Thunderbolt 4 ring. Stream routed experts from local SSDs, divide model storage approximately equally, keep each node's runtime working set near 4 GB, support an initial 32K context, and investigate **10 or more single-stream decode tokens/s**.

The target is a gate, not a forecast. A correct lower-throughput engine is useful evidence; an incorrect or memory-paging engine does not pass regardless of speed.

## Non-goals for the first release

- General model translation or support for multiple model families.
- Multi-user serving, continuous batching, training, vision, or audio.
- Full 262K context before the 32K path passes.
- MTP/speculative decoding until streamed-expert verification has a measured net win.
- ANE or CPU co-execution before GPU/SSD/network overlap is proven; shared-package bandwidth may make them regressions.
- Dynamic cluster membership. A run starts with four verified nodes and fails cleanly if a required node disappears.

## Why not a simpler decomposition

### Four-stage layer pipeline

Reject as the throughput architecture. One autoregressive token depends on the previous sampled token, so one request cannot occupy four layer stages concurrently. It divides storage and state but leaves single-stream critical time as the sum of stage times. The retired TTDD implementation measured this penalty on slower Ethernet.

### Replicated dense backbone plus expert parallelism only

Reject for the 4 GB/node goal. Qwen's dense/PLE/runtime floor and complete per-sequence state are replicated on every node, leaving too little for a useful aggregate expert cache and Metal/network scratch. It also repeats all dense GPU work.

### Conventional tensor parallelism everywhere

Reject as a complete solution. Splitting experts by individual matrices multiplies communication and loses the natural expert-owned SSD/cache boundary. Qwen's GDN, QSA, PLE, and hyper-connections also have different partition rules.

### Selected hybrid

Use tensor/head sharding for dense operators, whole-expert ownership for MoE, and PLE table partitioning with replicated projections. Every node participates in every layer. The residual and router decisions are replicated; weights, recurrent state, expert storage, and most caches are divided.

## Model geometry that drives the design

The TT geometry records describe:

- 48 layers: 36 Gated DeltaNet (GDN) and 12 query-sparse attention (QSA) layers.
- Hidden width 2560, four hyper-connection streams of combined width 10240.
- 512 routed experts per layer, top 10, FFN width 640, one shared expert.
- 24 query heads and 2 KV heads for QSA; 16 K heads and 48 V heads for GDN.
- One PLE layer with 16 n-gram lookup heads and a large FP16 table.
- Untied embedding and LM head over a 248,320-token vocabulary.

The packer must derive and validate these values from the completed install's configuration rather than hard-code a second independent geometry contract.

The intended source precision is 4-bit group-64 routed experts, 8-bit group-64 other quantized matrices, BF16 norms/convs, and FP16 n-gram rows. KV starts at 8-bit with a 4-bit experiment only after parity tests. A routed expert occupies a 2,768,896-byte aligned record.

## Four approximately equal node packages

Create four packages under:

```text
~/Downloads/TTDD/models/qwen38-flash-next-hybrid/<node-id>/
```

Each package has its own immutable manifest, payload files, and verification receipt. The cluster has a separate manifest binding all four package hashes, topology, model identity, converter version, and TTDD format version.

Each node owns:

| Component | Initial partition |
| --- | --- |
| Routed experts | Experts `128*n .. 128*n+127` from every layer: 6,144 experts, about 15.84 GiB packed |
| PLE table | Four of 16 n-gram heads and their contiguous row ranges; about one quarter of the table |
| Dense matrices | Deterministic row/column/head shards needed by the operators below; about one quarter of large matrix payload |
| Dependency-critical small weights | Replicated HC input mixers, PLE projections, QSA indexers, and routers, recorded separately from sharded payload |
| QSA/GDN state | Pairwise QSA KV ownership and local GDN/query-head state; replicated indexer metadata as documented |
| Shared experts | Twelve layers per node, unless measurements favor replication |
| Embeddings/LM head | Balanced vocabulary ranges; exact partition follows operator implementation |
| Tokenizer/config/router metadata | Replicated small metadata required for identical decisions |

The initial estimate is about 41 GiB per node before manifests and filesystem overhead, not four arbitrary byte ranges of one monolithic file. Equal logical ownership matters more than splitting a file at byte offsets.

A node package must be independently checksummed and installable without contacting another node. The MacBook is not part of the measured Thunderbolt ring, so do not assume it can distribute directly over that fabric. Measure the available ingestion path; a verified staged copy may use Tailscale/Ethernet to a ring node and then direct Thunderbolt for redistribution. Resume completed ranges and never publish a package until its receipt is complete.

## Runtime data model

Every node maintains the same sequence identity, token history, sampled token, and replicated residual streams. All state that is not bitwise replicated is keyed by `(session, sequence_slot, layer, shard)` from the beginning.

State includes more than KV:

- QSA raw/pooled keys and quantized values.
- GDN delta state and convolution tails.
- Hyper-connection stream state.
- PLE convolution history and current token-derived row IDs.
- Expert-cache generations, in-flight reads, and pinned Metal buffers.

At 32K, demand-grown state is mandatory. Do not preallocate full context for every possible slot. A session owns state on the same shards across tokens; migration requires a complete checkpoint including GDN/PLE state, not KV alone.

## Dense operator partitioning

### GDN

Replicate the input residual from the previous collective. Column/head-shard QKV and gate projections, keeping each recurrence head indivisible. Each node updates only its local K/V-head state.

The subsequent RMS norm is over the **entire 48-head V output**, not each local head. Each node computes its local FP32 sum of squares and participates in a small sum-of-squares all-reduce before normalization. Only after the global norm scale is known does each node normalize its local V heads and run the row-parallel output projection over them, emitting an FP32 partial block output. Thus every GDN layer has a scalar pre-output collective plus the block-output collective.

### QSA

Column-shard query projections and keep query heads indivisible. The two KV heads are shared by query-head groups: store each KV head on the two nodes that own its consumers rather than on all four. Attention is computed locally for owned query heads. The output projection consumes local head outputs and emits an FP32 partial residual.

The four indexer heads are independent of the 24 main query heads and feed one shared block selection. Replicate the small indexer projections, pooling, scoring, and deterministic selection on every node; do not split indexer work according to main-query ownership. Account for duplicated raw/pooled indexer state and its compute in the memory/time ledger. Stable index ordering and tie behavior are part of the correctness contract.

### Hyper-connections and small projections

The HC input mix is dependency-critical: its full up-projection sum is required before sigmoid, stream gating, and construction of the attention/MoE input. Replicate the small input-mix projections on every node and compute this step locally. The historical tensor inventory estimates roughly 0.6 GiB of raw INT8 weights for the 96 in-layer mixers plus the final mixer; the packer must record the exact quantized footprint. This trades memory for removal of two pre-block collectives per layer.

The block-output HC contribution remains sharded and joins the layer's dense all-reduce. Router matrices are small enough to replicate if that removes a collective and produces identical top-k decisions. There is one block-output collective per layer plus the GDN pre-output sum-of-squares collective. Replicated HC input mixing prevents additional hidden pre-attention or pre-MoE sums.

### Dense collectives

Use one deterministic ring all-reduce per layer for the **2560-wide attention/GDN block output**. That is 10 KiB per rank at FP32. Each of the 36 GDN layers also needs a preceding FP32 sum-of-squares all-reduce before its global RMS norm. The initial schedule therefore has **84 dense collectives/token**: 48 block-output and 36 GDN scalar collectives. HC input mixing and block injection are computed locally from replicated HC state; the 10240-wide HC state itself is not reduced.

A fused alternative could carry local sum-of-squares beside an unnormalized block partial and scale the reduced result afterward, but that changes multiply/association order. It is a later optimization candidate only after numerical and output-quality qualification, not the correctness baseline.

After that collective, every node applies the attention HC write, computes the replicated MoE HC input mix, and only then evaluates the router. The MoE HC write occurs after the separate expert exchange; the design contains two HC read/write transitions per layer, not one implicit residual add.

Use a fixed rank and accumulation order. Convert to the reference storage precision only at the same semantic point as the single-node implementation. Numerical parity must be measured; tensor decomposition changes floating-point association and must not be declared bit-exact by construction.

### Embedding, LM head, and sampling

For input embedding, the node owning the token's vocabulary range broadcasts the FP32/BF16 embedding vector; every node then forms the same four residual streams. After the final layer, every node applies the replicated final HC input mix. Vocabulary-ranged LM-head shards compute local logits from the same mixed hidden vector.

For greedy decode, use a deterministic global `(logit, token_index)` reduction with token index as the tie-break. For sampled decode, all-gather the complete logits in vocabulary order and run the same fixed-seed sampler on every node, or designate one sampler and broadcast its token with the sampler-state hash. The initial implementation should qualify greedy decode before sampled decode. The selected token is part of the replicated run state and drives the next embedding/PLE lookup. Include these outside-the-layer exchanges in the token budget.

## Routed and shared experts

After the attention HC write and MoE HC input mix, every node computes the same router top-10 indices and normalized weights. Each whole routed expert has exactly one authoritative owner. Because the MoE input and route are replicated, each owner already knows which local experts to evaluate: **no remote activation request or request/response round trip is required**. For each selected expert:

1. The owner reads or reuses the local expert record.
2. Gate/up work may start when the front segment arrives; down work follows the back segment.
3. The owner writes an FP32 contribution into the selected expert's original slot, applying the routing weight exactly once.
4. A sparse expert exchange places remote contributions into the same slots on every node.
5. Each node sums the routed slots in reference order, adds the separately gated shared-expert result, and applies the MoE HC write.

Do not sum node-level subtotals on a host in arbitrary peer order. Preserve the original top-k slot order and reference multiply/add points. A zero contribution must represent an unowned slot without changing numerics.

Two exchange candidates require a microbenchmark before final selection:

- **Rotating reducer:** owners send sparse FP32 rows to one layer reducer; the reducer performs the ordered routed reduction, adds the gated shared result, and broadcasts the 2560-wide MoE block output. Every node then applies the same MoE HC write. This minimizes total payload replication but needs an overlay route for non-neighbors.
- **Sparse ring all-gather:** a slot-addressed buffer circulates around the physical ring and each owner fills only its slots. This uses only direct links and preserves ownership naturally, but sends the full slot buffer through every hop.

Select from measured per-layer latency under concurrent SSD and Metal load, not raw iperf bandwidth. The sparse ring is the initial fallback because it needs no IP forwarding.

The shared expert's owning node computes the shared MLP without its scalar gate and sends that vector through the expert exchange. Every node computes the same scalar gate, completes the routed top-k sum first, and then adds `sigmoid(shared_gate) * shared_output` at the reference's addition point before the MoE HC write. The shared result is not inserted as an eleventh routed expert. Replicate shared-expert weights only if measurement shows that the extra memory is worth more than the removed communication.

The initial format has one authoritative evaluator per selected expert. If later measurements justify replicated hot experts, a deterministic election rule must select exactly one evaluator/contribution; replicas may not produce duplicate additions or change ownership hashes without a new package-format version.

## PLE/n-gram path

The table is partitioned by its 16 head ranges, four heads per node. Row IDs depend on token IDs and fixed PLE constants, not on routed-expert outcomes. After a token is known, each node gathers its local rows immediately. Before PLE evaluation, all-gather all 16 FP16 rows: only 5,120 bytes/token.

Each node then has the complete embedding input and evaluates replicated PLE key/value projections locally. The historical tensor inventory estimates about 31.25 MiB of raw INT8 projection weights; the package manifest records the exact quantized footprint. This is deliberate replication: a head-sharded projection would produce only partial sums, while PLE's grouped normalization and nonlinear signed-square-root gate require the full key, value, and current residual before the layer-1 GDN body. A post-block collective would be too late.

This policy avoids replicating the large table and adds only one small all-gather at the PLE layer. PLE table reads and row hash order must match the reference exactly, including per-head prime sizes and padding. Row reads and IDs can be prefetched; residual-dependent computation cannot start early.

## SSD cache and prefetch

The old fixed slot counts are not TTDD defaults. Budget from measured physical working set on an 8 GB M2.

Initial per-node budget target, measured as physical footprint rather than nominal allocation:

| Area | Design allowance |
| --- | ---: |
| Quartered dense/PLE/head weight mappings | Initially about 1.25 GiB, subject to exact package measurement |
| Replicated HC input mixers, PLE projections, QSA indexers, and routers | Initially about 0.7–0.9 GiB including metadata; record exact bytes |
| Local expert Metal slots | Use only the remaining budget after all other allocations; 1.25 GiB is a planning cap, not an entitlement |
| 32K sequence state | Pairwise main QSA KV plus replicated indexer and local GDN state; initial arithmetic allowance about 0.35 GiB |
| Network, Metal, tokenizer, and execution scratch | Bounded target about 0.4 GiB and accounted separately |
| **Total TTDD physical footprint** | **4 GiB hard design limit per node**, including transient prefill and network buffers |
| OS and safety reserve | Keep the remaining physical memory available; any sustained paging fails the gate |

These are allowances to validate, not permission to under-allocate required buffers. If correct execution exceeds 4 GiB, reduce expert slots or redesign ownership; do not silently use swap. Record every allocation class in bytes for both prefill and decode.

Use 16 KiB-aligned records, reusable shared Metal buffers, explicit generation/pin metadata, and at most one demand read for a given expert generation. Prioritize globally hot experts across the aggregate cache. Predictive next-layer routing is allowed only after it beats demand/locality caching under the same prompt set and memory cap.

The cold SSD baseline implies that a cacheless design cannot reach 10 tok/s. All-miss routed traffic is 1.23779 GiB/token. The **sum of four isolated-node four-reader rates** is 4.7515 GiB/s; it is an arithmetic aggregate, not a simultaneously measured cluster rate. Using that sum, SSD-only service within 100 ms requires at least 61.6% hits even with perfect balance; the slowest balanced node (node3, 1.022 GiB/s) requires about 67.0%. A simultaneous loaded test may lower the usable aggregate. A routing trace must report per-layer hit rate, bytes read, owner balance, and the value of each cache GiB before optimization proceeds.

## Communication implementation

Use persistent point-to-point connections on the direct 10.44 networks; Tailscale remains administration/control only. The data plane has preallocated frame storage, length-bounded messages, explicit protocol/model/topology hashes, `TCP_NODELAY`, and no per-token connection setup or allocation loops.

Swift 6.4 actors may own the control plane. The latency-critical data plane should use dedicated threads or an explicitly measured event-loop design; it must not depend on cooperative-pool scheduling luck. Metal command queues, socket waiters, and SSD reads need independent progress so one blocked peer cannot stop local GPU/SSD work.

A timeout or malformed frame aborts the run with node, peer, layer, sequence, and phase. There is no silent retry across a partially applied recurrent state. Recovery starts from a complete verified checkpoint.

## Overlap schedule

The steady-state layer schedule should expose independent work:

1. Finish the previous MoE exchange and MoE HC write; every node has identical wide residual state.
2. At the PLE layer, issue token-derived row reads, all-gather the 5,120 bytes of rows, and complete replicated PLE normalization/gating before the layer body.
3. Compute replicated attention HC input mixing, then local attention/GDN projections and state updates. At each GDN layer, all-reduce the global V-output sum of squares before local RMS normalization and output projection.
4. All-reduce the 2560-wide block output; apply the attention HC write and replicated MoE HC input mix locally.
5. Evaluate the identical router on every node. Each owner immediately starts its selected local misses/compute; no remote activation requests are sent.
6. Exchange routed and ungated shared-expert contributions while local SSD/GPU work proceeds.
7. Reduce routed slots in order, add the gated shared result, apply the MoE HC write, and prepare the next layer.
8. After layer 48, perform final HC mixing, vocabulary-ranged logits, deterministic sampling, and the next token/embedding broadcast.

No `waitUntilCompleted` per tiny operator. Group work into a small number of Metal command buffers, use shared events for producer/consumer dependencies, and instrument CPU wait separately from GPU busy time. Avoid CPU router readback if a GPU-resident router/ownership plan is faster; any such change must preserve discrete top-k parity.

## Performance contract

The target step is at most 100 ms/token. Maintain a complete ledger for dense GPU, expert GPU, exposed SSD, dense collective, expert exchange, host planning, sampling, and idle gaps. `GPU busy` alone is not a step budget.

Before full implementation, a real 48-layer schedule model and one-layer prototype must show a credible path below 100 ms. Specifically:

- Measure dense and expert operator time on actual hybrid shards.
- Measure both expert exchanges and all 84 dense collectives with real top-10 sparsity under concurrent SSD/Metal load, plus embedding/PLE/logit/token exchanges.
- Measure routing traces and cache hit rates on representative prompts.
- Account for the slowest node and the ring's shared hops.
- Reject the candidate schedule if exposed SSD plus nonoverlapped communication and GPU time exceed 100 ms without a measured remedy.

No 10+ claim is made until several complete runs generate correct text at 32K on all four nodes.

## Correctness and acceptance gates

1. **Package gate:** source install and every shard receipt verify; aggregate manifests reconstruct exactly the model tensor namespace.
2. **Single-node reference gate:** TTDD's unsharded FP16-state executor matches the approved TT/reference outputs for fixed prompts before distribution. Establish operator error bounds and stable tie behavior before enabling KV8.
3. **KV8 qualification gate:** compare KV8 against the FP16-state reference for numerical error, router/QSA decision margins, generated quality, and throughput. Do not demand universal bitwise equality between different numeric formats; define accepted tolerances before the run.
4. **Dense shard gate:** GDN, QSA/indexer, HC, PLE, embedding, and LM head satisfy the predeclared numerical and discrete-decision contracts independently. Tensor decomposition must be bit-reproducible across identical distributed runs, while cross-decomposition floating-point reassociation is evaluated explicitly.
5. **Expert exchange gate:** all ownership patterns, including all-local and all-remote top-k sets, preserve ordered results and routing weights.
6. **Four-node correctness gate:** generated output meets the approved reference-quality policy at 32K; decisions with sufficient numerical margin match exactly, ties use stable index ordering, and termination/tool-relevant behavior is correct.
7. **Memory gate:** every node's measured physical footprint stays at or below 4 GiB in prefill and decode without sustained paging; record cache, all state types, scratch, network buffers, and swap.
8. **Performance gate:** at least 10 decode tok/s sustained after warm-up on the frozen prompt set, with exact commands, commit, models, temperatures, and complete timing ledgers.
9. **Robustness gate:** clean failure for disconnect, timeout, corrupt frame, missing shard, and disk-short-read; no process or model left in a corrupt active state.

A performance result is valid only when its correctness and memory gates pass in the same configuration.

## Decisions deliberately left for measurement

- Rotating reducer versus sparse ring expert exchange.
- Exact per-node expert-slot count and hot-expert replication policy.
- KV8 versus KV4 after quality and memory measurements.
- GPU-resident versus host-assisted router planning.
- Prefetch depth and whether prediction adds value over hot-expert locality.
- Final prefill chunking strategy; decode throughput must not be optimized by making 32K prefill unusable.
- Whether 10 tok/s is physically attainable with the required 4 GB/node working-set target.
