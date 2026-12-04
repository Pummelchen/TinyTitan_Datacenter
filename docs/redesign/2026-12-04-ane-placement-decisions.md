# ANE placement owner decisions — 2026-12-04

**Status: the owner explicitly approved every recommendation below on 2026-12-04. All owner-placement-decision blockers are resolved.** This is placement authorization only: it does not claim composed correctness, hot-path integration, distributed 32K qualification, final release qualification, or implementation completion. It records existing evidence only; no node commands or new measurements were run for this documentation update.

The governing M5-4 requirement remains distributed prefill with fixed-shape partitions, frozen `ReferenceTolerance.fp16`, exact discrete decisions, deterministic repetition, and loaded 32K parity/latency/memory/zero-swap gates on all four nodes, amended only by the explicit Metal exemptions recorded here. For every non-exempt ANE graph, every executable operation must pass strict `MLComputePlan` `.neuralEngine` placement; merely using Core ML or placing only one operation on ANE is insufficient. **CPU compute is forbidden, tolerance changes are forbidden, blanket Metal fallback is forbidden, and ANE activation in decode or MTP is forbidden.** Any CPU/GPU fallback outside an exact owner-approved exemption remains a failed gate ([M5-4](2026-11-29-coding-plan-v3.md), [integration plan](2026-12-03-ane-integration-plan.md), [current status](2026-12-02-current-status.md)).

## Approval boundary and qualified base

Owner decision `c9ef0455` remains in force for exactly `hcAttnDown` and `hcMLPDown`, using the existing Metal inline-Q8 path. The rejected ANE graphs measured 3/2,560 attention-down mismatches (maximum absolute error 0.0046606064) and 1/2,560 MLP-down mismatches (0.0048446655). A four-stream ANE split plus add tree was worse: 23/2,560 and 14/2,560 mismatches, respectively. The 2026-12-04 approvals below add only their enumerated scopes; they do not create a general GDN, QSA, expert, nonlinear/state, decode, or MTP exemption ([ANE prefill report](2026-12-02-ane-prefill.md)).

Already qualified, without extending the approved boundaries:

- HC-MLP-up and layer-0/layer-3 routers have prefill-only hot-path integration evidence on node4. Registry-inactive execution is bit-identical to Metal; enabled execution is within frozen FP16 tolerance. The focused integration test, 9 `DistributedBackendTests`, 5 ANE engine tests, and 268 policy-compliant RuntimeTests pass. Decode/MTP ANE remains disabled and distributed 32K is not qualified ([integration evidence](../../benchmark/results/2026-12-04/ane-hotpath-integration.json)).
- The pipeline emits 15 artifacts per rank; all four ranks load 15/15 with strict placement, schema, tensor, rank, and package-digest checks ([registry evidence](../../benchmark/results/2026-12-04/ane-registry-load-15.json)). Artifact loading is not composed-operator or 32K qualification.
- Shared-expert gate/up have a narrow two-token integration pass, described below. DOWN and SwiGLU now have explicit Metal exemptions, but the complete composed shared-expert path remains unqualified.

## Owner decisions — approved 2026-12-04

Each row is an independent, explicit owner approval. No row expands another row's scope.

| Scope | Owner-approved placement | Decision status |
| --- | --- | --- |
| Composed GDN `gdnInProjQKV` / `gdnInProjZ` / `gdnOutProj` | Metal only for this exact composed three-projection path. `gdnInProjA/B` are not exempt. | **Approved — decision blocker resolved** |
| Composed QSA `qsaQProj` / `qsaKProj` / `qsaVProj` / `qsaOProj` / `qsaIndexQ` / `qsaIndexK` | Metal only for these exact six projections. | **Approved — decision blocker resolved** |
| QSA score normalization/softmax, selection, and attention state | Metal only for these named score/state operations; discrete selections must remain exact. | **Approved — decision blocker resolved** |
| `moeSharedDown` | Metal only for shared-expert DOWN. Gate/up remain ANE; SwiGLU has its own exemption below. | **Approved — decision blocker resolved** |
| Routed-expert Q4 DOWN | Metal only for routed-expert DOWN. Gate/up remain ANE; routing decisions and weights must remain exact. | **Approved — decision blocker resolved** |
| Grouped RMSNorm | Metal only for the named production grouped RMSNorm graph. | **Approved — decision blocker resolved** |
| HC SiLU-scale | Metal only for the named production HC SiLU-scale graph. | **Approved — decision blocker resolved** |
| SwiGLU | Metal only for the nonlinear SwiGLU graph, not qualified ANE gate/up projections. | **Approved — decision blocker resolved** |
| Routing softmax | Metal only for routing softmax; exact routes, top-k payload, and weights remain mandatory. | **Approved — decision blocker resolved** |
| GDN recurrence | Metal only for the named production recurrence/state graph. | **Approved — decision blocker resolved** |
| PLE-row state | Metal only for the named production PLE-row state graph; rows must remain exact. | **Approved — decision blocker resolved** |

The qualified HC-MLP-up and layer-0/layer-3 routers, shared-expert gate/up, and routed-expert gate/up remain on ANE. `gdnInProjA/B` also remain ANE-only and may enter the composed hot path only after their composed gates pass; their direct zero-mismatch evidence is not composed qualification. Every other non-exempt prefill operation remains fail-closed ANE-only.

A narrower per-projection GDN/QSA Metal exemption is not granted: the composed failures are not attributed to one projection. Any such narrower split would require later evidence and another explicit owner decision.

## 1. Composed GDN projections

### Measured evidence and qualified boundary

The rejected experiment used high+residual FP16 weights and compared direct projections with the production Metal inline-Q8 GEMM oracle on node4, rank 3, layer 0:

| Direct stage | Mismatches | Maximum absolute error |
| --- | ---: | ---: |
| `gdnInProjQKV` | 0 | 0.0010703206 |
| `gdnInProjZ` | 0 | 0.0011219978 |
| `gdnOutProj` | 0 | 0.0008996725 |

Those direct passes did **not** compose. The two-token composed test failed with **4 out-of-tolerance outputs**. Recorded examples are:

- column 443: observed 0.0075683594, expected 0.006515503, delta 0.0010528564, budget 0.001006562;
- column 1068: observed 0.01574707, expected 0.016983032, delta 0.0012359619, budget 0.0010433358.

The experiment was reverted, was never production-integrated, changed no tolerance, and received no Metal fallback ([composed-negative evidence](../../benchmark/results/2026-12-04/ane-attention-composed-negative.json)).

**New direct evidence:** standalone `gdnInProjA` and `gdnInProjB` each executed one ANE `ios16.linear` on node2, rank 1, layer 0, batch 8, with 5,120 input columns and 12 output rows. Using duplicated activations and high+residual FP16 weights under `ReferenceTolerance.fp16`:

| Direct stage | Compared elements | Mismatches | Maximum absolute error | Repeated / padded-partial deterministic |
| --- | ---: | ---: | ---: | --- |
| `gdnInProjA` | 96 | 0 | 0.0007495284 | yes / yes |
| `gdnInProjB` | 96 | 0 | 0.00071299076 | yes / yes |

All four ranks now have direct zero-mismatch numerical qualification with deterministic repeated and padded-partial outputs ([all-rank evidence](../../benchmark/results/2026-12-04/ane-gdn-aux-all-ranks.json)). There is no production integration, and `composedGDNQualified` is explicitly false. Thus A/B add two direct-projection passes; they do not repair or qualify composed GDN ([GDN A/B evidence](../../benchmark/results/2026-12-04/ane-gdn-aux.json)). Their packages use raw tensor stage names and filenames. `ANEPrefillStage` now includes A/B, and the strict registry loader passes 2/2 partitions on every rank with exact descriptors and ANE-only `ios16.linear` placement ([loader evidence](../../benchmark/results/2026-12-04/ane-gdn-aux-loader.json)). This is runtime-load validation only, not composed GDN or hot-path integration.

### Tested and rejected ANE alternative

The high+residual direct formulation is qualified in isolation but rejected for the tested composed GDN path because the composition failed frozen tolerance. No replacement composed formulation has passed. The new A/B graphs are additional direct evidence, not a tested fix for the failed composition.

### Owner decision and consequences

**Approved: only the composed QKV/Z/out path may use production Metal.** This new three-stage exemption is separate from `c9ef0455`; it removes the owner placement blocker, not the correctness gate. The reverted ANE candidate must not ship as qualified evidence. Existing Metal arithmetic is the authorized candidate, but full composed reference parity is still required. The approval does not exempt A/B, RMSNorm, or any QSA operation. GDN recurrence has only its own separate exemption below. A/B remain ANE-only behind a later composed pass, not on the strength of their direct results.

### Required gates after approval

Freeze the exact three-stage Metal scope and prove the composed Metal/ANE boundary without changing tolerance. For A/B, prove strict all-operation ANE placement and direct plus composed numerical parity, with repeated and padded-partial determinism, before integration. Require single-node composed parity against the approved unsharded FP16 reference and exact state behavior, then distributed 32K prefill parity, determinism, loaded latency, memory, and zero swap on all four nodes. Direct-projection evidence alone is never the closing gate.

## 2. Composed QSA projections

### Measured evidence and qualified boundary

All six direct residual projections—`qsaQProj`, `qsaKProj`, `qsaVProj`, `qsaOProj`, `qsaIndexQ`, and `qsaIndexK`—had zero mismatches with ANE-only `ios16.linear` placement in the rejected experiment. The latest residual-artifact qualification recorded:

| Direct stage | Batch | Compared outputs | Mismatches | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| Q | 8 | 24,576 | 0 | 0.0010911226 |
| K | 8 | 2,048 | 0 | 0.0010061264 |
| V | 8 | 2,048 | 0 | 0.00093352795 |
| O | 16 | 40,960 | 0 | 0.0010230541 |
| index Q | 8 | 4,096 | 0 | 0.0012683868 |
| index K | 8 | 1,024 | 0 | 0.0011897087 |

The node4/rank-3/layer-3 two-token composed test then failed with **22 assertion failures**. Maximum score error was **0.026382446** against a budget of **0.0021738869** at that maximum. Selection arrays matched in that failed test, but this does not qualify the scores, the composed projections, or a standalone QSA state graph ([composed-negative evidence](../../benchmark/results/2026-12-04/ane-attention-composed-negative.json), [standalone report](2026-12-02-ane-prefill.md)).

### Tested and rejected ANE alternative

Four-way split-K used four ANE linear operations plus three ANE additions per model on node2/rank 1. It worsened every measured stage and introduced an index-Q mismatch:

| Stage | Default maximum error | Split-K maximum error | Split-K mismatches |
| --- | ---: | ---: | ---: |
| `qsaQProj` | 0.0011083782 | 0.0022125244 | not reported |
| `qsaOProj` | 0.00087299943 | 0.0015885830 | not reported |
| `qsaIndexQ` | 0.0012683868 | 0.0027503967 | 1 |
| `qsaIndexK` | 0.0011897087 | 0.0021631718 | not reported |

Split-K was rejected and not integrated. Neither direct zero-mismatch evidence nor ANE placement of the split operations rescues the failed composed result.

### Owner decision and consequences

**Approved: only the six named composed projections may use production Metal.** This resolves the projection-placement decision but does not qualify the rejected ANE composition or split-K. QSA score normalization/softmax, selection, and attention state have only their separate Metal approval below; GDN is not covered. Existing Metal projection arithmetic is the authorized candidate, while composed reference correctness and exact selections remain mandatory. No performance winner is established by the correctness artifacts.

### Required gates after approval

Keep the exemption frozen to the exact six stages and pass composed numerical and exact-selection gates without tolerance changes; split-K cannot be reused as qualified evidence. Then require single-node reference parity followed by distributed 32K parity, determinism, loaded latency, memory, and zero swap on all four nodes.

## 3. Shared-expert DOWN

### Measured evidence and qualified boundary

`moeSharedGate` and `moeSharedUp` are the qualified portion. On node1/rank 0/layer 0, the prefill-only integration test compared **2 tokens × 2,560 outputs/token**, passed within `ReferenceTolerance.fp16`, used 192 shared-up output rows, left the registry-inactive Metal path unchanged, and failed closed at `moeSharedGate` with an empty registry. Independent verification executed 1 test with 0 failures in 30.703 seconds ([shared gate/up evidence](../../benchmark/results/2026-12-04/ane-shared-gate-up.json)).

The artifact explicitly says `sharedDown` is unqualified, nonlinears remain Metal, and complete shared-expert ANE integration is false. Those unchanged Metal portions defined the test's control boundary and were not exemptions at measurement time. The owner has since approved Metal for `moeSharedDown` and SwiGLU only; that later authorization does not retroactively qualify the artifact or complete shared-expert integration.

For DOWN, rank-local slices and padded variants failed strict placement. The whole-expert alternative assembled the four rank mirrors into a batch-8, width-640, 2,560-output qualification graph on node2, but failed before numerical qualification with exactly:

```text
ANE shared DOWN qualification failed: unqualifiedOperation("ios16.linear")
```

There are therefore no qualified DOWN mismatch, determinism, or performance figures ([whole-expert evidence](../../benchmark/results/2026-12-03/ane-shared-down-whole-node2.txt), [qualifier](../../benchmark/ane_shared_down.swift), [ANE prefill report](2026-12-02-ane-prefill.md)).

### Tested and rejected ANE alternative

Both the padded rank-local approach and whole-expert assembly were tested and rejected by strict ANE placement. This is a placement failure, not evidence that DOWN passed numerically with too large an error.

### Owner decision and consequences

**Approved: only `moeSharedDown` may use production Metal.** This resolves the DOWN placement decision and permits qualified ANE gate/up to compose with Metal DOWN. SwiGLU is separately exempt below; gate/up remain ANE. The shared expert is therefore intentionally hybrid, not fully ANE. Whether this composition improves loaded prefill latency is unmeasured, and complete composed integration remains open.

### Required gates after approval

Require composed shared-expert gate/up/DOWN parity with the qualified ANE gate/up path and Metal DOWN/SwiGLU boundary under frozen tolerance. Preserve strict all-operation `.neuralEngine` placement and fail-closed missing-partition behavior for every non-exempt stage. Then run distributed 32K prefill parity, determinism, loaded latency, memory, and zero-swap gates on all four nodes. A two-token gate/up pass is not a DOWN or full-expert gate.

## 3A. Routed-expert Q4 projections

The production prefill routed-expert path currently executes Q4 gate/up/down projections on Metal. A standalone layer-0/expert-0/rank-0 qualifier now proves direct gate/up ANE execution: each has 0/1,536 mismatches, deterministic repeated and padded-partial outputs, and maximum errors 0.0007945895 (gate) and 0.0009062886 (up). Routed DOWN fails strict placement with `unqualifiedOperation("ios16.linear")` on CPU and has no numerical qualification ([routed evidence](../../benchmark/results/2026-12-04/ane-routed-q4.json)). The required source mapping is the `routed.layer.N.expert.M` placement family with 36-byte Q4 tiles, not Q8 `shared.layer.N` records. Existing shared-expert gate/up evidence does not cover routed experts, and the existing HC-down exemption does not apply. Exact routing and composed routed-expert execution remain unqualified.

### Owner decision and consequences

**Approved: only routed-expert DOWN may use production Metal.** This is a bounded DOWN exemption, not an exemption for gate/up, shared experts, routing top-k payload, or any other projection. Routing softmax has only its own separate approval. Existing Metal DOWN arithmetic is the authorized candidate; composed exact-route and resource gates remain required, and no routed speedup is measured.

### Required gates after approval

Require source-tile identity, strict all-operation ANE placement for gate/up and every other non-exempt graph, frozen-tolerance numerical parity, exact ordered routes and weights, repeated/padded-partial determinism, fail-closed missing partitions, and composed routed+shared expert parity. Then run distributed 32K parity, exact-route, loaded-latency, memory, and zero-swap gates on all four nodes.

## 4. RMSNorm, SiLU-scale, SwiGLU, and routing softmax

### Measured evidence and qualified boundary

Fixed-shape FP16 probes used a 128×128 input, width 128, 4 layers, and 200 iterations with `cpuAndNeuralEngine`. **Every executable operation was CPU-assigned**, including SwiGLU's `ios16.linear:u`:

| Probe | CPU-assigned operations | Median prediction | p95 | p99 |
| --- | --- | ---: | ---: | ---: |
| RMSNorm | `mul:sq`, `reduce_mean:ms`, `add:eps`, `rsqrt:r`, `mul:xn`, `mul:y` | 0.035750 ms | 0.044416 ms | 0.051333 ms |
| SwiGLU | `linear:u`, `mul:neg`, `exp:exp`, `add:den`, `real_div:sig`, `mul:gated`, `mul:y` | 0.046833 ms | 0.052834 ms | 0.057291 ms |
| Softmax | `reduce_max:mx`, `sub:sh`, `exp:ex`, `reduce_sum:sm`, `real_div:y` | 0.042333 ms | 0.045458 ms | 0.051917 ms |

These are placement/latency probes, not production numerical-parity results and not Metal-versus-ANE timings. Their checksums do not establish reference correctness, and their latencies do not predict loaded distributed prefill performance. No production RMSNorm, SwiGLU, or routing-softmax graph is currently ANE-qualified ([nonlinear evidence](../../benchmark/results/2026-12-03/ane-nonlinear-node2.txt), [probe definitions](../../tools/ane_nonlinear_probe.py)). The fixed-shape `[128,320]` HC SiLU-scale probe now has a strict placement result: the first `ios16.mul` is CPU-assigned, so it is not ANE-qualified and received no exemption ([SiLU evidence](../../benchmark/results/2026-12-04/ane-silu-scale.json)). Its production formula is `s=FP16(x)/4`, `y=FP16(s/(1+exp(-s)))`.

### Tested and rejected ANE alternative

The fixed-shape Core ML probe for each family was tested and rejected for the ANE-only requirement because strict placement failed for every operation. No alternate formulation has passed all-operation ANE placement and numerical qualification.

### Owner decisions and consequences

**The owner independently approved Metal for each named production graph: grouped RMSNorm, HC SiLU-scale, SwiGLU, and routing softmax.** These are four graph-specific exemptions, not a blanket nonlinear fallback. The rejected CPU-assigned probes remain unqualified and cannot be integrated as ANE results or reused as CPU compute. SwiGLU's qualified gate/up projections remain ANE-only; only its nonlinear sigmoid/multiply portion is exempt. Routing/top-k payload behavior and route weights must remain exact. No performance consequence is claimed from the probe timings.

### Required gates after approval

Record and enforce each exact Metal operation boundary, then run composed parity to ensure splitting adjacent ANE projections and Metal nonlinears does not alter results under frozen tolerance. Preserve strict placement of every operation in each ANE-retained graph, repeated/padded-partial determinism, and exact routes/top-k payloads where applicable. Require single-node reference parity and distributed 32K loaded latency/memory/zero-swap qualification on all four nodes; routing decisions must remain exact.

## 5. GDN recurrence, QSA attention state, and PLE-row state

### Measured evidence and qualified boundary

No production GDN recurrence, QSA selection/attention-state, or PLE-row graph has passed strict all-operation ANE placement plus numerical/determinism qualification. The earlier dynamic gated-attention probe preferred CPU at **8, 64, 512, and 2,048 key positions**. Flat matrices, elementwise reductions, and arithmetic masking also selected CPU at 64 positions. These failures motivated fixed-shape partitions; they are not state-graph qualification ([partition-selection evidence](2026-12-02-ane-prefill.md)).

The failed composed QSA test did report matching selection arrays, which is useful bounded evidence about that run only. It does not override the 22 assertion failures or qualify a standalone state graph. There is no equivalent production-state pass for GDN recurrence or PLE rows.

### Tested and rejected ANE alternative

The dynamic gated-attention formulation was tested and rejected on placement across the recorded key-position shapes. No revised fixed-shape production GDN-recurrence, QSA-state, or PLE-row alternative is qualified. It would be incorrect to claim either that ANE state execution is proven impossible or that an untested fixed-shape graph is likely to pass.

### Owner decisions and consequences

**The owner independently approved Metal for GDN recurrence, QSA score normalization/softmax plus selection and attention state, and PLE-row state.** These are narrow named-graph exemptions, not a blanket state fallback. Existing Metal state implementations are authorized candidates, but chunk/state/checkpoint equivalence and exact discrete behavior still require proof. No latency consequence can be quantified from current artifacts, and no other state or nonlinear graph is exempt by association.

### Required gates after approval

Require frozen-tolerance numerical parity, repeated and padded-partial determinism, exact QSA selections, exact PLE rows, and GDN recurrent-state/checkpoint equivalence across chunk boundaries at the new ANE/Metal boundaries. Keep every non-exempt graph under strict all-operation ANE placement. Then require distributed 32K prefill parity, exact discrete behavior, determinism, loaded latency, memory, and zero swap on all four nodes.

## Exact sequence after the owner decisions

1. **Decisions recorded; do not expand them.** The placement table and current status record every owner-approved stage/graph and explicit Metal boundary; this documentation step is complete. Keep `ReferenceTolerance.fp16` unchanged. Recognize only `hcAttnDown`/`hcMLPDown` plus the exact 2026-12-04 exemptions above; every other missing or non-ANE operation remains fail-closed. CPU compute and blanket fallback remain forbidden.
2. **Implement only the approved placements.** This implementation step remains open. Build revised fixed-shape ANE graphs for scopes retained as ANE-only, and wire only the explicitly approved Metal exemptions. Keep decode and MTP on their existing Metal paths; M5-4 activation remains prefill-only and must not activate ANE in decode or MTP.
3. **Qualify direct partitions before composition.** On the target nodes, verify every executable ANE operation with strict `MLComputePlan`, validate layer/stage/rank/tensor/package-digest metadata, compare under frozen tolerance, and repeat full and padded-partial inputs for bit determinism. Treat direct GDN A/B and all other direct passes as prerequisites, never as composed qualification.
4. **Complete fail-closed hot-path interception.** Wire the selected composed GDN/QSA, attention-HC, routed/shared-expert, RMSNorm/SiLU-scale/SwiGLU/softmax, QSA score/selection/state, GDN-state, and PLE boundaries. Missing artifacts or invalid placement must abort every non-exempt stage; only the exact HC-down and newly approved scopes may use Metal.
5. **Pass composed single-node correctness and regressions.** Compare against production Metal and the approved unsharded FP16 reference under predeclared frozen tolerances. Require exact QSA selections/routes/PLE rows, recurrent/checkpoint state equivalence, and deterministic repetition. Rerun the focused integration suites and policy-compliant RuntimeTests; do not reuse the reverted GDN/QSA or split-K candidates as evidence.
6. **Rebuild, package, deploy, and attest artifacts.** Compile/package on the MacBook, deploy required binaries/artifacts under `~/Downloads/TTDD`, and verify schema, digest, rank, tensor, strict placement, and expected partition counts on every node. Perform the normal four-console/ring/fan/network/memory/process preflight before distributed execution.
7. **Pass the distributed M5-4 gate.** On all four nodes, prove loaded 32K prefill parity and exact discrete decisions, repeat for determinism, and record prefill latency, physical memory, and zero swap in the same configuration. Preserve the current ≤5,120 MiB/node ceiling; a CPU/GPU fallback outside an explicit owner exemption fails the gate.
8. **Close the implementation scope.** Audit code and evidence, update current status and the project tracker with actual measured results, then commit/push the completed reviewed scope and synchronize the wiki under the standing workflow. Do not describe direct, composed, or artifact-load evidence as a completed 32K gate.
9. **Run final release qualification separately.** Build/attest/deploy final current `main`, then pass sustained 32K decode at **≥20.0 tok/s**, with verified correctness, zero swap, and **≤5,120 MiB/node** in that same configuration. ANE prefill qualification alone does not satisfy this final gate.
