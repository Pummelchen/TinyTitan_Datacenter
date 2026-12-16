# ANE prefill integration plan (M5-4, post owner decision)

> **Historical:** This plan's device-placement basis was removed on 2026-12-16.
> Device placement is unrestricted; the plan is retained for technical context.

Status: **design proposed — not implemented, not gate-qualified.**
Decision basis: owner decision `c9ef0455` (HC-down on Metal, all other
production-planned prefill projections ANE-only) and the M5-4 gate text in
`2026-11-29-coding-plan-v3.md:230-234`. Prerequisite audit:
`2026-12-02-ane-prefill.md` "Owner decision and integration-precondition
audit" (commit `82188eb7`).

## Placement table

| Stage | Target device | Evidence |
| --- | --- | --- |
| `qsaQProj` `qsaKProj` `qsaVProj` `qsaOProj` `qsaIndexQ` `qsaIndexK` | ANE-only Core ML partitions | qualified 0 mismatches (`ane_qsa` runs, `2026-12-02-ane-prefill.md`) |
| `gdnInProjQKV` `gdnInProjZ` `gdnOutProj` | ANE-only | qualified 0 mismatches |
| `hcAttnUp` `hcMLPUp` `moeRouterGate` `moeSharedGate` | ANE-only | qualified 0 mismatches |
| `hcAttnDown` `hcMLPDown` | **Metal inline-Q8 (exact parity)** | owner decision; ANE variants fail 3/1 frozen tolerance |
| `moeSharedUp` `moeSharedDown` | ANE-only **after** exporter support for `shared.layer.L` record sections | Q8 tiles under `shared.layer.N` placements (corrected audit, `2026-12-02-ane-prefill.md`) |
| nonlinears (grouped RMSNorm, SiLU-scale, SwiGLU, routing softmax) and attention state (GDN recurrence, QSA selection, PLE rows) | ANE fixed-shape graphs **after** per-graph `MLComputePlan` proof | probe shows elementwise/reductions tend to CPU-place; each graph must qualify or remain Metal with a documented gate exemption decision by the owner |
| decode path (K=0 and speculative draft/verify) | unchanged Metal | M5-4 scope is prefill; decode perf is the ≥20 tok/s track |

## Interception points (current code)

All production batched-prefill projections are fused inside single Metal
command buffers; ANE substitution therefore splits command buffers and
marshals FP16 through Core ML predictions:

1. `Sources/Runtime/DistributedBackendAttention.swift:444` `hcReadAndGDN` and
   `:711` `hcReadAndQSA` — attention input/output projections
   (`gdnInProjQKV/Z`, `gdnOutProj`, `qsaQ/K/V/O`, `qsaIndexQ/K`) plus the HC
   read graphs (`hcAttnDown`→Metal, `hcAttnUp`→ANE).
2. `Sources/Runtime/DistributedBackend.swift:593` `hc.write_read_router_batch`
   — `moeRouterGate` (line 638), HC MLP graphs (615/624).
3. `Sources/Runtime/DistributedBackend.swift:938` `shared.batch_gemm` —
   `moeSharedGate` (949) and, once extraction lands, `moeSharedUp/Down`.

Contract for substitution: a stage executes on ANE only if
`ANEPrefillRegistry.partition(layer:stage:)` returns a partition whose
`descriptor.batchSize ≥` the live chunk width (prefill chunks are ≤8 tokens;
partitions compile at batch 8, O-proj variants at 16) **and** the strict
`.neuralEngine` `MLComputePlan` verification passed at load. Any missing
partition falls back to Metal **only for the owner-exempted HC-down graphs**;
for every other stage the prefill must fail closed when the ANE artifact is
absent (gate: "a CPU/GPU fallback is a failed gate").

## Sequenced work items

1. **Shared-expert export mapping** (task #12): extend
   `tools/export_ane_qsa.py`/`benchmark/ane_qsa.swift` to read
   `shared.layer.L` placements (Q8, per-record gate/up interleave stride 5440,
   down section at `base + C*5440`, rank rotation `layer%4` with C=192/128)
   and export/qualify `moeSharedUp`/`moeSharedDown`; routed experts use the
   same mapping with Q4 36-byte tiles from `routed.layer.N.expert.M`.
2. **Nonlinear/state graph qualification**: export + `MLComputePlan` proof
   for grouped RMSNorm, SiLU-scale, SwiGLU, router softmax/top-k payload
   retention; ANE-eligible graphs become partitions, CPU-assigned ones get an
   owner decision before registry wiring.
3. **Registry wiring**: `DistributedBackendConfiguration` gains
   `anePrefill: ANEPrefillLoadConfig?` (default nil = current behavior);
   loader validates metadata binding (tensor/rank/packageDigest) per node;
   interception at the three points above; retire dead
   `Sources/Runtime/ANEPrefillQSA.swift`.
4. **Artifact pipeline/deploy**: MacBook compiles `.mlpackage` per
   (layer, stage, rank) into `~/Downloads/TTDD/models/ane-prefill-<digest>/`
   with a sidecar index; node verifies against manifest digests at boot.
5. **Gates**: single-node batched prefill parity vs the approved unsharded
   FP16 reference with predeclared tolerances and exact discrete decisions;
   determinism repeat; then distributed 32K prefill latency/memory/zero-swap
   on all four nodes. Each gate is a separate committed evidence package.

## Non-goals

- No ANE execution on the decode step in this milestone (perf track owns that
  study).
- No tolerance changes; frozen `ReferenceTolerance.fp16` stands.
- No `--mtp-k` interaction: MTP verify may continue on Metal while the
  prefill-only flag is exercised.

## Routed gate/up feasibility sizing (2026-12-04, design note)

Routed-expert selection is dynamic per token (top-4 of 8 experts per MoE
layer), so ANE substitution needs per-(layer, expert) gate/up graphs. Sizing
from `SlicedExpertLayout` (channels 192/128 per rank, rotation `(layer+expert)
%4`): FP16 gate_up per expert ≈ 2 × C × 2560 × 2 B ≈ 1.97/1.31 MB →
48 layers × 8 experts ≈ 768 MB/rank of artifacts — disk-feasible. The binding
constraint is residency: each compiled Core ML program pins an E5RT arena
(sister-TT evidence: ~1 GB per resident model, load latency 6.7–37.5 s), so
384 individually resident partitions are impossible. The viable shape is TT's
**one multifunction program per layer** (8 expert functions sharing a weight
blob, ~16 MB/layer, one resident model swapped per layer, 48 loads per
256-token prefill ≈ 5–30 min of load latency at TT's measured rates) — which
is itself likely a net loss unless load latency drops by an order of
magnitude. Conclusion: routed gate/up ANE interception is **not currently
viable on perf grounds**; the owner-approved Metal Q4 path stays, and this
note documents why rather than leaving the plan item open-ended. The 32K
prefill gate can still be satisfied with routed experts on Metal because the
owner explicitly approved routed DOWN on Metal; routed gate/up ANE would need
a future re-evaluation (e.g., persistent-corecache improvements) with fresh
measurements.
