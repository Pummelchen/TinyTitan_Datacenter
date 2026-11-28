# TTDD architecture audit — 2026-11-28

## Verdict

The proposal is suitable for continued measurement, not yet for full implementation. The audit found additional dependency and token-loop defects after the first independent review. They are corrected in the design and implementation plan in the same change as this record.

No inference-engine code was written or audited as working software. The 10+ tok/s target remains unproven.

## Sources checked

- `docs/redesign/2026-11-28-distributed-engine-design.md`
- `docs/redesign/2026-11-28-implementation-plan.md`
- `docs/redesign/2026-11-28-four-node-baseline.md`
- `legacy/pre-redesign/tools/qwen38_reference.py`: reference dependency and addition order
- Current benchmark sources and accepted raw JSON

The retired reference is used to establish operator semantics, not as the new implementation base.

## Findings and resolutions

### AUD-001 — The schedule omitted the second HC transition pair

**Severity: blocker before correction.** The reference performs attention HC read → attention/GDN → attention HC write → MoE HC read → MoE → MoE HC write on every layer. Treating the dense collective as a generic residual tail could feed the router the wrong input or skip a state update.

**Resolution:** the design now names both transitions. The dense all-reduce carries only the attention/GDN block output. Every node then applies attention HC write and MoE HC read locally. The MoE HC write follows the expert exchange.

### AUD-002 — Dense collective carried the wrong conceptual buffer

**Severity: blocker before correction.** An earlier draft used a 40 KiB, 10240-element FP32 dense payload. HC state is replicated; the block output that needs reduction is 2560 elements.

**Resolution:** dense payload is now **10 KiB/rank/layer** at FP32. HC input mixing/injection stays local. Ring latency remains an open measurement, but bandwidth and buffer ownership no longer conflate HC state with block output.

### AUD-003 — Remote expert requests were unnecessary

**Severity: performance/logic defect before correction.** After the attention HC write and MoE HC read, every node has the same MoE input and router result. Sending each owner an activation request adds a round trip without supplying new information.

**Resolution:** every owner derives its selected local work independently and starts SSD/Metal work immediately. Expert communication is one-way contribution exchange. The implementation plan has an explicit no-request assertion and loaded one-way collective tests.

### AUD-004 — Shared expert could be added at the wrong point

**Severity: numerical correctness defect before correction.** A shared expert is not an eleventh routed expert. The reference sums routed contributions, computes the shared MLP, applies its scalar sigmoid gate, and adds that result at a distinct point.

**Resolution:** the owner sends the ungated shared vector. Routed slots are reduced first; the scalar-gated shared result is added once, followed by MoE HC write. The rotating reducer broadcasts the resulting 2560-wide MoE block, not an ambiguously defined residual.

### AUD-005 — The token loop was incomplete

**Severity: blocker before correction.** Vocabulary-ranged embedding/LM head storage was listed without complete communication, sampling, or tie semantics.

**Resolution:** the design now specifies owner-broadcast embedding, final HC mixing, sharded logits, deterministic greedy `(logit, token_index)` reduction, and a separately qualified sampled path using ordered logits or a designated sampler plus token/state hash. These exchanges join the per-token timing model.

### AUD-006 — Hot-expert replication could double-count output

**Severity: future correctness risk.** Replicated experts conflict with the statement that every expert has one owner unless one evaluator is elected.

**Resolution:** the initial format has one authoritative evaluator per selected expert. Any later hot-expert replication requires deterministic election, exactly one contribution, and a versioned ownership manifest.

### AUD-007 — Memory allowances could sum above the hard limit

**Severity: planning defect.** The previous table's upper allowances exceeded 4 GiB even though the footprint limit was hard.

**Resolution:** expert slots now receive only the measured remainder after every other allocation. The 1.25 GiB value is a planning cap, not an entitlement. Correct execution may not silently exceed 4 GiB or use swap; cache capacity shrinks or the architecture is revised.

### AUD-008 — SSD aggregate was overstated as a direct measurement

**Severity: evidence-labeling defect.** The 4.7515 GiB/s figure is the sum of isolated-node runs, not a simultaneous four-node measurement.

**Resolution:** all documents now call it an arithmetic aggregate. The all-miss corpus remains 1.23779 GiB/token. The resulting 61.6% aggregate and 67.0% slow-node hit thresholds are necessary SSD-only estimates under perfect balance, not achieved cluster results. Loaded simultaneous testing remains required.

### AUD-009 — Distribution assumed an unverified MacBook Thunderbolt path

**Severity: operational defect.** The MacBook is not a member of the measured four-node ring.

**Resolution:** the plan no longer assumes direct MacBook→node Thunderbolt distribution. Ingestion must be measured; verified staging can use Tailscale/Ethernet to one ring node followed by direct ring redistribution.

### AUD-010 — Prefill needed an explicit operator contract

**Severity: coverage gap.** Chunked prefill was listed, but decode-only GEMV validation did not cover batched prefill arithmetic.

**Resolution:** the unsharded gate now covers both decode GEMV and prefill GEMM. The prefill gate covers chunk boundaries, per-position QSA decisions, expert union/batching, full state handoff, peak memory, and time to first token.

### AUD-011 — Sharded GDN omitted global RMS normalization

**Severity: blocker found by the final independent re-check.** GDN RMS norm covers the entire 48-head V output. Independent per-node normalization is numerically wrong, and the block-output collective occurs too late to supply the norm scale.

**Resolution:** each of 36 GDN layers now all-reduces its local FP32 sum of squares before local normalization/output projection, then performs the block-output all-reduce. The correctness baseline has 84 dense collectives/token. Post-projection norm scaling is only a later numerics-qualified optimization.

### AUD-012 — Slow-node cache threshold used the wrong rate

**Severity: arithmetic reporting defect.** The slowest four-reader result is node3's 1.022198 GiB/s, not 1.061 GiB/s.

**Resolution:** the balanced slow-node threshold is corrected to 67.0%; the 61.6% aggregate threshold remains correct.

## Arithmetic re-check

- Expert record: 2,768,896 bytes = 169 × 16 KiB.
- All-miss routed traffic: `48 × 10 × 2,768,896 = 1,329,070,080 B = 1.23779296875 GiB/token`.
- Isolated four-reader sum: `1.061 + 1.061 + 1.022 + 1.607 = 4.751 GiB/s` from rounded displayed values; calculations use the raw JSON sum 4.751510166 GiB/s.
- Required aggregate hit fraction: `1 − (4.751510166 × 0.1) / 1.23779296875 = 61.62%`.
- Slowest balanced-node hit fraction (node3 raw four-reader rate): `1 − (1.022198 × 0.1) / (1.23779296875 / 4) ≈ 67.0%`.
- Dense block output: `2560 × 4 B = 10,240 B = 10 KiB/rank/layer`.
- Routed slot buffer: `10 × 2560 × 4 B = 102,400 B = 100 KiB`, excluding the separate shared vector.
- PLE row gather: `16 × 160 × 2 B = 5,120 B = 5 KiB/token`.

The memory allowance of approximately 0.35 GiB at 32K remains plausible but not proven: pairwise KV8, replicated raw/pooled indexer state, local GDN state, scales, and PLE history must all be included in the measured allocation ledger.

## Remaining blockers, intentionally unresolved

1. The source conversion must complete and produce a verified install and usable reference runner.
2. Real routing traces must establish hit rate and owner balance at the cache capacity that fits the 4 GiB limit.
3. Swift collective latency must be measured under simultaneous SSD/Metal/network load, including outside-layer exchanges.
4. A real GDN and QSA hybrid-layer prototype must prove correctness and a credible 100 ms/token schedule before 48-layer implementation.
5. The owner must approve the proposed architecture and authorize implementation.

These are measurement/decision gates, not documentation bugs to be resolved by assertion.
