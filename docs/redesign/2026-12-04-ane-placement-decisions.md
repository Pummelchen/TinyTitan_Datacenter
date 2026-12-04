# ANE placement owner decision sheet — 2026-12-04

**Status: decision aid only; no placement option in this document is approved by default.** A blank owner choice means that the existing rule remains unchanged. This sheet neither grants a Metal exemption nor changes the frozen FP16 tolerance. It uses existing evidence only; no node commands or new measurements were run for it.

The governing M5-4 requirement remains distributed ANE prefill with fixed-shape partitions, frozen `ReferenceTolerance.fp16`, exact discrete decisions, deterministic repetition, and loaded 32K parity/latency/memory/zero-swap gates on all four nodes. For every non-exempt ANE graph, every executable operation must pass strict `MLComputePlan` `.neuralEngine` placement; merely using Core ML or placing only one operation on ANE is insufficient. A CPU/GPU fallback outside an explicit owner exemption is a failed gate ([M5-4](2026-11-29-coding-plan-v3.md), [integration plan](2026-12-03-ane-integration-plan.md), [current status](2026-12-02-current-status.md)).

## Existing approval boundary and qualified base

The **only approved prefill Metal exemption** is owner decision `c9ef0455` for exactly `hcAttnDown` and `hcMLPDown`, using the existing Metal inline-Q8 path. The rejected ANE graphs measured 3/2,560 attention-down mismatches (maximum absolute error 0.0046606064) and 1/2,560 MLP-down mismatches (0.0048446655). A four-stream ANE split plus add tree was worse: 23/2,560 and 14/2,560 mismatches, respectively. The approval does **not** cover GDN, QSA, shared-expert DOWN, nonlinear/state graphs, routed experts, decode, or MTP ([ANE prefill report](2026-12-02-ane-prefill.md)).

Already qualified, without extending that exemption:

- HC-MLP-up and layer-0/layer-3 routers have prefill-only hot-path integration evidence on node4. Registry-inactive execution is bit-identical to Metal; enabled execution is within frozen FP16 tolerance. The focused integration test, 9 `DistributedBackendTests`, 5 ANE engine tests, and 268 policy-compliant RuntimeTests pass. Decode/MTP ANE remains disabled and distributed 32K is not qualified ([integration evidence](../../benchmark/results/2026-12-04/ane-hotpath-integration.json)).
- The pipeline emits 15 artifacts per rank; all four ranks load 15/15 with strict placement, schema, tensor, rank, and package-digest checks ([registry evidence](../../benchmark/results/2026-12-04/ane-registry-load-15.json)). Artifact loading is not composed-operator or 32K qualification.
- Shared-expert gate/up have a narrow two-token integration pass, described below. Their test leaving DOWN and nonlinears on Metal is a test boundary, **not** an owner exemption for those operations.

## Decisions requested

The owner may choose separately by row; no row implies a choice in another row.

| Unresolved scope | Narrowest decision on the existing evidence | Owner choice |
| --- | --- | --- |
| Composed GDN `gdnInProjQKV` / `gdnInProjZ` / `gdnOutProj` | Keep this composed path ANE-only and require a corrected implementation, or explicitly exempt only this three-projection composed path to Metal. `gdnInProjA/B` remain a separate ANE-only scope. | ______ |
| Composed QSA `qsaQProj` / `qsaKProj` / `qsaVProj` / `qsaOProj` / `qsaIndexQ` / `qsaIndexK` | Keep all six composed projections ANE-only and require a corrected implementation, or explicitly exempt only these six projections to Metal. Attention state and softmax are not included. | ______ |
| `moeSharedDown` | Keep DOWN ANE-only and require a placement-qualified graph, or explicitly exempt only `moeSharedDown` to Metal. Gate/up and nonlinears are not included. | ______ |
| Routed-expert Q4 DOWN | Keep DOWN ANE-only pending strict placement and composed proof, or explicitly exempt only routed DOWN to Metal. Gate/up have direct ANE evidence; exact routing decisions are not included. | ______ |
| Grouped RMSNorm; HC SiLU-scale; SwiGLU; routing softmax | For each named graph independently, keep it ANE-only pending a strict-placement qualified graph, or explicitly exempt that named production graph to Metal. No blanket nonlinear exemption is requested. | RMSNorm: ______; SiLU-scale: ______; SwiGLU: ______; softmax: ______ |
| GDN recurrence; QSA score normalization/softmax, selection, and attention state; PLE-row state | For each named state graph independently, keep it ANE-only pending qualification, or explicitly exempt that named production state graph to Metal. No blanket state exemption is requested. | GDN: ______; QSA score/softmax/selection/state: ______; PLE: ______ |

A narrower per-projection GDN/QSA Metal exemption is not decision-ready: the composed failures are not attributed to one projection. Obtaining such attribution would require later evidence and another explicit owner decision; it cannot be inferred from this sheet.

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

### Narrow owner choices and consequences

- **Keep the composed QKV/Z/out path ANE-only.** The reverted candidate must not ship. A revised composition must again prove direct and composed correctness under frozen tolerance. Correctness remains blocked until that pass; there is no measured production prefill speedup to claim while engineering continues. A/B also remain ANE-only and require their own composed integration proof.
- **Explicitly exempt only the composed QKV/Z/out path to production Metal.** This would be a new, three-stage exemption, not part of `c9ef0455`. It would remove the failed ANE composition from the production candidate while preserving existing Metal arithmetic; full composed reference parity would still be required. It would retain Metal work and forgo any unmeasured ANE benefit for these stages. It would not exempt A/B, recurrence, RMSNorm, or any QSA operation. A/B could remain ANE-only only behind a later composed pass, not on the strength of their direct results.

### Required gate after either choice

For an ANE choice, prove strict all-operation ANE placement and direct plus composed numerical parity, including A/B when integrated, with repeated and padded-partial determinism. For a Metal exemption, freeze the exact three-stage scope and prove the composed Metal/ANE boundary without changing tolerance. In both cases, require single-node composed parity against the approved unsharded FP16 reference, exact state behavior, then distributed 32K prefill parity, determinism, loaded latency, memory, and zero swap on all four nodes. Direct-projection evidence alone is never the closing gate.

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

### Narrow owner choices and consequences

- **Keep all six composed projections ANE-only.** The current composed candidate and split-K remain rejected. A different implementation must pass frozen composed parity and exact selection gates. This preserves the ANE requirement but has no qualified production integration or measured end-to-end prefill performance yet.
- **Explicitly exempt only these six projections to production Metal.** This would be a new exemption bounded to the projection group; it would not exempt QSA score/selection/softmax state, GDN, or nonlinears. It would use the existing Metal projection arithmetic rather than the failing ANE composition, but composed reference correctness must still be gated. It retains Metal projection cost and gives up any unmeasured ANE benefit for the six stages; no performance winner is established by the correctness artifacts.

### Required gate after either choice

An ANE decision requires a new composed candidate with strict all-operation ANE placement, zero frozen-tolerance mismatches, exact QSA selections, and determinism; split-K cannot be reused as qualified evidence. A Metal decision requires the exact six-stage exemption to be recorded and the resulting composed path to pass the same numerical and exact-selection gates without tolerance changes. Both then require single-node reference parity followed by distributed 32K parity, determinism, loaded latency, memory, and zero swap on all four nodes.

## 3. Shared-expert DOWN

### Measured evidence and qualified boundary

`moeSharedGate` and `moeSharedUp` are the qualified portion. On node1/rank 0/layer 0, the prefill-only integration test compared **2 tokens × 2,560 outputs/token**, passed within `ReferenceTolerance.fp16`, used 192 shared-up output rows, left the registry-inactive Metal path unchanged, and failed closed at `moeSharedGate` with an empty registry. Independent verification executed 1 test with 0 failures in 30.703 seconds ([shared gate/up evidence](../../benchmark/results/2026-12-04/ane-shared-gate-up.json)).

The artifact explicitly says `sharedDown` is unqualified, nonlinears remain Metal, and complete shared-expert ANE integration is false. Those unchanged Metal portions define the test's control boundary; they are **not approved production exemptions**.

For DOWN, rank-local slices and padded variants failed strict placement. The whole-expert alternative assembled the four rank mirrors into a batch-8, width-640, 2,560-output qualification graph on node2, but failed before numerical qualification with exactly:

```text
ANE shared DOWN qualification failed: unqualifiedOperation("ios16.linear")
```

There are therefore no qualified DOWN mismatch, determinism, or performance figures ([whole-expert evidence](../../benchmark/results/2026-12-03/ane-shared-down-whole-node2.txt), [qualifier](../../benchmark/ane_shared_down.swift), [ANE prefill report](2026-12-02-ane-prefill.md)).

### Tested and rejected ANE alternative

Both the padded rank-local approach and whole-expert assembly were tested and rejected by strict ANE placement. This is a placement failure, not evidence that DOWN passed numerically with too large an error.

### Narrow owner choices and consequences

- **Keep `moeSharedDown` ANE-only.** Gate/up remain qualified, but complete shared-expert integration stays blocked until a DOWN graph passes strict placement and numerical/determinism gates. No complete-ANE shared-expert performance claim is available.
- **Explicitly exempt only `moeSharedDown` to production Metal.** This would newly permit ANE gate/up to compose with Metal DOWN while leaving nonlinear operations to their own decisions. It would avoid DOWN Core ML transfer and retain Metal DOWN cost; whether the hybrid improves loaded prefill latency is unmeasured. It would not make the shared expert fully ANE and would not authorize Metal gate/up or SwiGLU.

### Required gate after either choice

For ANE DOWN, require strict all-operation `.neuralEngine` placement, frozen-tolerance numerical parity against the appropriate source/production oracle, and repeated plus padded-partial determinism. For either placement, require composed shared-expert gate/up/DOWN parity with the qualified gate/up path and fail-closed behavior for every non-exempt missing partition. Then run distributed 32K prefill parity, loaded latency, memory, and zero-swap gates on all four nodes. A two-token gate/up pass is not a DOWN or full-expert gate.

## 3A. Routed-expert Q4 projections

The production prefill routed-expert path currently executes Q4 gate/up/down projections on Metal. A standalone layer-0/expert-0/rank-0 qualifier now proves direct gate/up ANE execution: each has 0/1,536 mismatches, deterministic repeated and padded-partial outputs, and maximum errors 0.0007945895 (gate) and 0.0009062886 (up). Routed DOWN fails strict placement with `unqualifiedOperation("ios16.linear")` on CPU and has no numerical qualification ([routed evidence](../../benchmark/results/2026-12-04/ane-routed-q4.json)). The required source mapping is the `routed.layer.N.expert.M` placement family with 36-byte Q4 tiles, not Q8 `shared.layer.N` records. Existing shared-expert gate/up evidence does not cover routed experts, and the existing HC-down exemption does not apply. Exact routing and composed routed-expert execution remain unqualified.

### Narrow owner choices and consequences

- **Keep routed DOWN ANE-only.** Implement and qualify a fixed-shape DOWN partition before hot-path interception. Exact expert IDs, order, weights, and top-k decisions must remain unchanged; no routed speedup is currently measured.
- **Explicitly exempt only routed DOWN to Metal.** This would be a new bounded exemption for DOWN, not for routing softmax/top-k, gate/up, shared experts, or any other projection. Existing Metal arithmetic remains the candidate, but composed exact-route and resource gates are still required.

### Required gate after either choice

Require source-tile identity, strict all-operation ANE placement for every non-exempt graph, frozen-tolerance numerical parity, exact ordered routes and weights, repeated/padded-partial determinism, fail-closed missing partitions, and composed routed+shared expert parity. Then run distributed 32K parity, exact-route, loaded-latency, memory, and zero-swap gates on all four nodes.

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

### Narrow owner choices and consequences

Decide each graph independently:

- **Keep a named graph ANE-only.** Its current probe cannot be integrated as an ANE result. A revised fixed-shape graph must prove placement and correctness. This retains the ANE requirement but leaves that production graph unintegrated and provides no measured speedup.
- **Explicitly exempt only that named production graph to Metal.** This would be a new graph-specific exemption. RMSNorm, HC SiLU-scale, SwiGLU, and softmax each require a separate affirmative choice; selecting one does not select the others. SwiGLU's already qualified gate/up projections remain ANE-only—only the nonlinear sigmoid/multiply portion could be exempted. Softmax routing/top-k payload behavior must remain exact. Metal exemptions retain GPU nonlinear work; ANE redesign has unmeasured performance. The CPU-assigned probe timings cannot choose between them.

### Required gate after either choice

For each ANE-retained graph, require strict placement of every operation, frozen-tolerance numerical parity, repeated/padded-partial determinism, and exact routes/top-k payloads where applicable. For each Metal-exempt graph, record its exact operation boundary and run composed parity to ensure splitting adjacent ANE projections and Metal nonlinears does not alter results. All choices then require single-node reference parity and distributed 32K loaded latency/memory/zero-swap qualification on all four nodes; routing decisions must remain exact.

## 5. GDN recurrence, QSA attention state, and PLE-row state

### Measured evidence and qualified boundary

No production GDN recurrence, QSA selection/attention-state, or PLE-row graph has passed strict all-operation ANE placement plus numerical/determinism qualification. The earlier dynamic gated-attention probe preferred CPU at **8, 64, 512, and 2,048 key positions**. Flat matrices, elementwise reductions, and arithmetic masking also selected CPU at 64 positions. These failures motivated fixed-shape partitions; they are not state-graph qualification ([partition-selection evidence](2026-12-02-ane-prefill.md)).

The failed composed QSA test did report matching selection arrays, which is useful bounded evidence about that run only. It does not override the 22 assertion failures or qualify a standalone state graph. There is no equivalent production-state pass for GDN recurrence or PLE rows.

### Tested and rejected ANE alternative

The dynamic gated-attention formulation was tested and rejected on placement across the recorded key-position shapes. No revised fixed-shape production GDN-recurrence, QSA-state, or PLE-row alternative is qualified. It would be incorrect to claim either that ANE state execution is proven impossible or that an untested fixed-shape graph is likely to pass.

### Narrow owner choices and consequences

Decide GDN recurrence, QSA selection/attention state, and PLE-row state independently:

- **Keep a named state graph ANE-only.** Integration of that graph remains blocked until a fixed-shape partition passes placement and state-aware correctness gates. There is no qualified ANE state performance result.
- **Explicitly exempt only that named production state graph to Metal.** This would be a new, narrow exemption and would not extend to any other state or nonlinear graph. It preserves the existing Metal state implementation as the candidate but still requires proof of chunk/state/checkpoint equivalence. It retains Metal state work and forgoes an unmeasured ANE opportunity; no latency consequence can be quantified from current artifacts.

### Required gate after either choice

For ANE state, require strict all-operation placement, frozen-tolerance numerical parity, repeated and padded-partial determinism, exact QSA selections, exact PLE rows, and GDN recurrent-state/checkpoint equivalence across chunk boundaries. For Metal-exempt state, require the same state/discrete correctness at the new ANE/Metal boundaries and freeze the exemption to the named graph. Every choice then requires distributed 32K prefill parity, exact discrete behavior, determinism, loaded latency, memory, and zero swap on all four nodes.

## Exact sequence once decisions are supplied

1. **Record the decisions without expanding them.** Update the placement table and current status with each owner-selected stage/graph and each explicit Metal boundary. Keep `ReferenceTolerance.fp16` unchanged. Continue to recognize only `hcAttnDown`/`hcMLPDown` plus any newly and explicitly approved exemptions; every other missing or non-ANE operation remains fail-closed.
2. **Implement only the selected placements.** Build revised fixed-shape ANE graphs for scopes retained as ANE-only, and wire only the explicitly approved Metal exemptions. Keep decode and MTP on their existing Metal paths; M5-4 activation remains prefill-only.
3. **Qualify direct partitions before composition.** On the target nodes, verify every executable ANE operation with strict `MLComputePlan`, validate layer/stage/rank/tensor/package-digest metadata, compare under frozen tolerance, and repeat full and padded-partial inputs for bit determinism. Treat direct GDN A/B and all other direct passes as prerequisites, never as composed qualification.
4. **Complete fail-closed hot-path interception.** Wire the selected composed GDN/QSA, attention-HC, routed/shared-expert, RMSNorm/SiLU-scale/SwiGLU/softmax, QSA score/selection/state, GDN-state, and PLE boundaries. Missing artifacts or invalid placement must abort every non-exempt stage; only the exact HC-down and newly approved scopes may use Metal.
5. **Pass composed single-node correctness and regressions.** Compare against production Metal and the approved unsharded FP16 reference under predeclared frozen tolerances. Require exact QSA selections/routes/PLE rows, recurrent/checkpoint state equivalence, and deterministic repetition. Rerun the focused integration suites and policy-compliant RuntimeTests; do not reuse the reverted GDN/QSA or split-K candidates as evidence.
6. **Rebuild, package, deploy, and attest artifacts.** Compile/package on the MacBook, deploy required binaries/artifacts under `~/Downloads/TTDD`, and verify schema, digest, rank, tensor, strict placement, and expected partition counts on every node. Perform the normal four-console/ring/fan/network/memory/process preflight before distributed execution.
7. **Pass the distributed M5-4 gate.** On all four nodes, prove loaded 32K prefill parity and exact discrete decisions, repeat for determinism, and record prefill latency, physical memory, and zero swap in the same configuration. Preserve the current ≤5,120 MiB/node ceiling; a CPU/GPU fallback outside an explicit owner exemption fails the gate.
8. **Close the implementation scope.** Audit code and evidence, update current status and the project tracker with actual measured results, then commit/push the completed reviewed scope and synchronize the wiki under the standing workflow. Do not describe direct, composed, or artifact-load evidence as a completed 32K gate.
9. **Run final release qualification separately.** Build/attest/deploy final current `main`, then pass sustained 32K decode at **≥20.0 tok/s**, with verified correctness, zero swap, and **≤5,120 MiB/node** in that same configuration. ANE prefill qualification alone does not satisfy this final gate.
