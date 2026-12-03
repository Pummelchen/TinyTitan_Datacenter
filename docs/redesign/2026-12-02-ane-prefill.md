# M5-4 distributed ANE prefill

## Current implementation state

`7f62f723` adds `ANEPrefillStage`, `ANEPrefillPartition`, and `ANEPrefillRegistry`, covering named QSA/GDN/HC/MoE projection stages with strict per-operation `MLComputePlan` neural-engine placement checks. The focused engine tests pass 3/3 on node1. This is generalized runtime scaffolding, not production prefill integration.

Fourteen linear stages now have real zero-mismatch compiled-model ANE evidence: six layer-3 QSA projections, three layer-0 GDN projections, two HC-up projections, two router/gate projections, and shared-expert UP. Shared-expert DOWN remains unqualified on placement. The owner has assigned HC-down to the exact Metal inline-Q8 path (`c9ef0455`); all other prefill projections remain ANE-only. Nonlinear/state qualification, production hot-path registry wiring, artifact deployment, and 32K parity/memory/latency remain open. Production ANE integration is not complete.

## Real QSA and GDN projection evidence

The generalized exporter supports contiguous row shards, sparse ordered GDN rows, column shards, pairwise KV replicas, and complete index replicas. `ANEPrefillStage` names the split `index_q_proj`/`index_k_proj` tensors that actually exist in the V3 package; the former combined `index_qk_proj` name was invalid for target layers. Node3's real-package placement tests pass 7/7, and the focused engine tests pass 3/3 on node4. The generic `ANEPrefillPartition` qualification driver proves that each model uses one `ios16.linear` operation on ANE.

| Projection | Batch | Compared outputs | Mismatches | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| Layer-3 Q | 8 | 24,576 | 0 | 0.0010911226 |
| Layer-3 K | 8 | 2,048 | 0 | 0.0010061264 |
| Layer-3 V | 8 | 2,048 | 0 | 0.0008780211 |
| Layer-3 O | 16 | 40,960 | 0 | 0.0010230541 |
| Layer-3 index Q | 8 | 4,096 | 0 | 0.0014090538 |
| Layer-3 index K | 8 | 1,024 | 0 | 0.001144886 |
| Layer-0 GDN QKV | 8 | 20,480 | 0 | 0.0011453629 |
| Layer-0 GDN Z | 8 | 12,288 | 0 | 0.0015375614 |
| Layer-0 GDN output | 16 | 40,960 | 0 | 0.0008996725 |
| Layer-0 MoE router | 8 | 4,096 | 0 | 0.0014572144 |
| Layer-0 shared-expert gate | 8 | 8 | 0 | 0.0006156266 |
| Layer-3 HC attention-up | 8 | 81,920 | 0 | 0.0033273697 |
| Layer-3 HC MLP-up | 8 | 81,920 | 0 | 0.0038261414 |

All models use package digest `1d19675b12555bd3da76549cde0a27d760d2673bcfe6f3f51397e8ab84f25490` on rank 3. The driver compares against original Q8 payload values using FP64 accumulation and checks repeated and padded-partial determinism.

The four HC mixing matrices and two router/gate matrices are complete replicas. The shared-gate stage was corrected from the nonexistent `mlp.shared_expert.gate_proj.weight` to the packaged `mlp.shared_expert_gate.weight`. HC-up requires zero-weight padding from 320 source columns to 2,048 physical columns for ANE placement; high+residual FP16 weights and duplicated inputs are combined into one linear, producing 4,096 physical inputs. HC-down uses the same high+residual formulation at 20,480 physical inputs without padding.

**HC-down remains unqualified.** Attention-down has 3/2,560 mismatches (maximum absolute error 0.0046606064) and MLP-down has 1/2,560 (0.0048446655), despite ANE placement and the best tested residual formulation. An explicit production Metal Q8 GEMM oracle reports the same 3/1 mismatches and matching maximum errors, so this is a real ANE-versus-production divergence, not merely FP64-reference strictness. The frozen FP16 tolerance was not changed and no fallback was enabled. The [combined HC/MoE result](../../benchmark/results/2026-12-02/ane-prefill/node4-hc-moe-replicas.json) records both qualified and failed stages.

GDN QKV/Z rows are head-interleaved rather than contiguous rank ranges. The loader and comparator preserve sorted placement order, reject overlap and out-of-global-bounds ranges, and verify exact local coverage; the real source-Q8 comparisons above validate that order. GDN output reuses the column-shard layout and batch-16 ANE placement. Machine-readable results: [QKV](../../benchmark/results/2026-12-02/ane-prefill/node4-layer0-gdn-qkv.json), [Z](../../benchmark/results/2026-12-02/ane-prefill/node4-layer0-gdn-z.json), and [output](../../benchmark/results/2026-12-02/ane-prefill/node4-layer0-gdn-out.json).

Index Q/K each read one complete nil-range replica owned by rank 0 and physically replicated to every rank. The loader requires exact full-row coverage and preserves every original Q8 byte before one FP16 materialization. Machine-readable results: [index Q](../../benchmark/results/2026-12-02/ane-prefill/node4-layer3-index-q.json) and [index K](../../benchmark/results/2026-12-02/ane-prefill/node4-layer3-index-k.json).

O owns a 2,560-row by 1,536-column rank-local shard of the global 2,560 by 6,144 tensor. Its unpadded batch-8 `linear` and `matmul` variants preferred CPU on node4 and were rejected. The unpadded batch-16 `linear` graph preferred ANE and passed numerical qualification; batch 32 and zero-padded input widths 2,048/2,560 also placed on ANE in the isolated shape probe. Batch 16 avoids the extra padded-column arithmetic. The [machine-readable O result](../../benchmark/results/2026-12-02/ane-prefill/node4-layer3-o.json) records the binding and shape.

## Qualified rank-local QSA projection

On December 2, node4 executed the real layer-3 query and gate projection from its installed V3 Qwen 3.8 package on the M2 Neural Engine. The fixed graph takes eight FP16 vectors of width 2,560 and produces eight rank-local vectors of width 3,072. The exporter reads the 192 sorted 16-row placements, applies their original unsigned Q8 weights and group-64 BF16 scales and biases in FP32, then rounds the effective weights once to FP16. Each compiled rank/layer constant matrix occupies 15 MiB. The model metadata binds it to the rank, tensor and package identity.

| Check on node4 | Result |
| --- | --- |
| Executable Core ML operations assigned to the ANE | 1 of 1, `ios16.linear` |
| Values compared against source Q8 weights with FP64 dot-product accumulation | 24,576 |
| Values outside the frozen repository FP16 tolerance | 0 |
| Maximum absolute error | 0.0010911226 |
| Repeated full batch and one-token zero-padded batch | Identical output bits for each matching input |

The qualification program uses eight distinct deterministic dense activation vectors. These measurements cover the projection and its weight binding. Real activation traces, full distributed prefill parity, 32K prefill performance, memory and zero swap remain separate gates. The [machine-readable result](../../benchmark/results/2026-12-02/ane-prefill/node4-layer3.json) identifies the package digest.

## Reproducing the check

Export on the MacBook with Python, NumPy and coremltools. Create the work directory inside the project. Build the Swift qualification binary using the release `Core` and `Package` modules and object files for arm64.

```sh
mkdir -p .runtime/ane-prefill
python3 tools/export_ane_qsa.py models/qwen38-flash-next-hybrid/node4 \
  .runtime/ane-prefill/layer3.mlpackage --layer 3
xcrun coremlcompiler compile .runtime/ane-prefill/layer3.mlpackage .runtime/ane-prefill
xcrun swiftc -swift-version 6 -warnings-as-errors -O -target arm64-apple-macos26.0 \
  -target-cpu apple-m2 -parse-as-library -I .build/release \
  .build/release/Core.o .build/release/Package.o \
  Sources/Runtime/ANEPrefillQSA.swift Sources/Runtime/ANEPrefillEngine.swift \
  Sources/Runtime/ReferenceParityComparator.swift benchmark/ane_qsa.swift \
  -o .runtime/ane-prefill/qualify-projection
```

Deploy the qualification binary and compiled model to the target node under `~/Downloads/TTDD/qualification/ane-prefill`. Run on that node.

```sh
cd ~/Downloads/TTDD/qualification/ane-prefill
./qualify-projection layer3.mlmodelc ~/Downloads/TTDD/models/qwen38-flash-next-hybrid/node4 3
```

## Partition selection

TT v6.3's full-attention graph provides the fixed-shape sidecar precedent. Its Qwen attention combines the folded sparse mask with score, softmax, value mixing and gating. Its exporter qualifies variants when at least one operation uses the ANE. TTDD checks every executable operation in its partition. [TT v6.3 exporter](https://github.com/Pummelchen/TinyTitan/blob/v6.3/tools/export_ane_prefill.py)

On node4 the dynamic gated attention graph preferred CPU at 8, 64, 512 and 2,048 key positions. Flat matrices, elementwise reductions and arithmetic masking also selected CPU at 64 positions. A compressed projection that chained three Core ML constant affine transforms assigned its linear operation to CPU. The historical matrix benchmark positive control placed all ten operations on ANE in the same environment. Consequently the qualified partition uses a materialized FP16 weight constant. GDN, QSA selection and attention, HC, PLE and streamed MoE still need qualified distributed ANE partitions.

## HC-down residual error: controlled on-device characterization (2026-12-03)

Two principled reformulations were exported (node4 rank, layer 3) and measured
on the physical ANE against both the FP64 source oracle and the production
Metal GPU oracle, under the unchanged frozen FP16 tolerance
(`ReferenceTolerance.fp16`, absolute 2^-10, relative 2^-8):

| Graph | Placement | attn-down mismatches | mlp-down mismatches |
| --- | --- | --- | --- |
| Combined [W_hi | W_res], 2×10240 dot (baseline) | 1× ios16.linear on ANE | **3/2560** (max 0.00466) | **1/2560** (max 0.00484) |
| 3-way mantissa [W_hi | W_res | W_res2], 3×10240 dot | 1× ios16.linear on ANE | 3/2560 (max 0.00466) | 1/2560 (max 0.00484) |
| Stream-partitioned, 4 per-stream [x_s | x_s] dots + add tree | 4× linear + 3× add, all ANE | 23/2560 (max 0.0108) | 14/2560 (max 0.0088) |

Findings:
- A placement probe (`tools/ane_add_probe.py`) first confirmed `ios16.add` and
  multiple `ios16.linear` execute on the Neural Engine (the earlier
  slice-based chunk was CPU-assigned; the multi-input split avoids that).
- Stream-partitioning is **worse**: shortening the accumulation chain saves less
  precision than the FP16 add-tree across four partials costs.
- The 3-way mantissa split is **identical** to 2-way (same count, same max
  error), which proves the residual 3/1 mismatches are **not** weight
  representation error — they come from the ANE `ios16.linear` internal
  accumulation across the ~10,240-term dot product, on outputs that sit at a
  low-magnitude tie boundary.
- Neither variant reaches zero mismatches without touching the frozen tolerance.
  This characterization was escalated to the owner without lowering the bar; the
  resulting Metal-path decision is recorded below.

Diagnostic build commands: the qualifier accepts the `hcAttnDownSP`,
`hcMLPDownSP`, `hcAttnDown3`, `hcMLPDown3` stage variants (see
`tools/export_ane_qsa.py` and `benchmark/ane_qsa.swift`; the partition engine
now supports multi-input feature splits). These are experiment tooling only and
are **not** integrated into the production prefill registry.

## Owner decision and integration-precondition audit (2026-12-03)

Owner decision (`c9ef0455`, recorded in the current-status doc):
`hcAttnDown`/`hcMLPDown` execute on the existing Metal inline-Q8 path with
exact parity; every other ANE prefill projection stays ANE-only with the
strict `MLComputePlan` `.neuralEngine` gate. The failed HC-down ANE graphs remain
available as characterization evidence but are neither qualified nor production-planned.

Integration-precondition audit of the deployed rank packages (node4 manifests,
read-only inspection):

- The hybrid base package (`models/qwen38-flash-next-hybrid/node4`) carries
  dense placements for the 14 qualified stages' tensors. The MLP expert weights
  **are** manifest-placed, but under distinct tensor namespaces rather than
  HF-style names: 48 `shared.layer.N` placements (shape [640, 2560], Q8
  68-byte tiles in `payloads/dense.bin`, rank-local channel slices such as
  `{offset: 512, length: 128}` for rank 3) and 24,576
  `routed.layer.N.expert.M` placements (Q4 36-byte tiles in
  `payloads/routed_experts.bin`), per `Sources/Package/Ownership.swift:10-84`
  and `Sources/Packer/TilePacker.swift:17-214`.
- A `shared.layer.L` record packs, per rank slice of C channels
  (C=192 for the two rotation ranks, 128 otherwise, rotation `layer%4`):
  gate rows at `base + i*(2*(hidden/64)*68)` and up rows at `+ (hidden/64)*68`
  (40 tiles × 68 B each), then down at `base + C*(hidden/64)*68*2` laid out
  row-major over local column groups
  (`downBase + k*(C/64)*68 + g*68`, global column `channelStart + g*64 + j`).
  So ANE export of `moeSharedUp`/`moeSharedDown` needs a placement-name and
  record-section mapping in the exporter/qualifier, not a new storage reader.
- The only placement-visible HF-named shared-expert tensors are the MTP-head
  ones in `models/qwen3.8-flash-next-v3-mtp1-overlay/node4` (`mtp.layers.0.…`,
  [640, 2560]/[2560, 640], complete replicas, `payloads/mtp.bin`).

Consequence for the M5-4 sequence: `moeSharedUp`/`moeSharedDown` (and later
routed experts) need an **exporter mapping** from the `shared.layer.L` /
`routed.layer.L.expert.M` placements plus the intra-record section math above —
no new storage reader. The integration order is therefore: exporter/qualifier
support for the shared-expert sections → ANE qualification of
up/down partitions → nonlinear/state-graph qualification
(RMSNorm/SiLU/softmax and GDN/QSA state, which the probe showed Core ML tends
to place on CPU) → registry wiring into `DistributedModelRunner.prefill` →
artifact pipeline → the distributed 32K parity/perf/zero-swap gate. Dead code
`Sources/Runtime/ANEPrefillQSA.swift` (no call sites) is slated for removal in
the integration change.


## Shared-expert qualification and runtime hooks (2026-12-03)

- `moeSharedUp` layer 0, rank-local `[128,2560]`, qualified on node4 with zero
  mismatches and maximum absolute error approximately 0.00079 (`e7b861e7`).
- `moeSharedDown` rank-local slices still fail `MLComputePlan` placement, including
  padded variants. It needs either whole-expert assembly from the four rank mirrors
  or a separate owner exemption; it is not qualified.
- The shared-record exporter/qualifier (`67de2fab`), artifact index (`14fe46c7`),
  and fail-closed backend registry hook (`988d3483`) are implemented. Nonlinear
  probe graphs exist (`ad76b370`) but have not run on a node. These capabilities
  do not constitute production prefill integration or a 32K gate result.


## HC/router hot-path integration (2026-12-04)

The first production prefill substitution scope is now qualified on node4. With
the registry installed but prefill activation disabled, `hcWriteReadRouterBatch`
is bit-identical to the original Metal path. With activation enabled only for
prefill, HC-MLP-up and router outputs match Metal within the unchanged frozen
FP16 tolerance. Decode and MTP do not enable this path. The focused integration
test, nine `DistributedBackendTests`, five ANE engine tests, and the full
policy-compliant 268-test RuntimeTests selection pass; see
`benchmark/results/2026-12-04/ane-hotpath-integration.json`.

Three integration faults were isolated without changing model arithmetic or
tolerances: HC-up input halves must be padded independently to 2,048 columns
before duplication; Core ML `Float16` outputs must be converted to `Float`
before upload to Metal buffers; and the router needs the same high+residual
weight formulation as HC-up to recover Q8-to-FP16 rounding error. Layer-0 and
layer-3 residual routers each pass 0/4,096 mismatches with ANE-only
`ios16.linear` placement.

The packaging/staging pipeline now includes both routers and emits 15 artifacts
per rank. Rebuilt packages load 15/15 on every node under strict placement,
schema, tensor, rank, and digest validation (`ane-registry-load-15.json`). This
is not complete ANE prefill: QSA/GDN/attention-HC/shared-expert interception,
shared-DOWN and nonlinear owner assignments, and distributed 32K gates remain.
