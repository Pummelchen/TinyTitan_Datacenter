# TTDD current implementation and qualification status — 2026-12-02

> **Superseded for current state (2026-12-11):** read
> [the main state reconciliation](2026-12-11-main-state-reconciliation.md) first. This
> page is retained as the M0–M4 qualified-evidence baseline; its deployed-binary,
> cache-capacity, and K=0 ledger statements are historical.

This is the authoritative current-state page. Revision identifiers pin each result. Dated A/B, design, and benchmark documents remain historical evidence; this page supersedes their old status banners. **2026-12-03 update:** the third-token decode regression was fixed in `eba753fa`; see [token-3 regression localization and fix](2026-12-03-token3-regression-fix.md).

## Current snapshot

- **December 7 transport recovery:** the staged release candidate `747d86d4…` passes two four-rank ring benchmarks and frozen five-token parity on every rank. The C transport now retries a lone inline message while the caller waits, including when a peer binds late. The earlier independent vendor/BPF outage remains unexplained. [Physical tests and remaining gaps](2026-12-07-tb4net-layer-probe.md#late-peer-qualification).

- **December 8 media qualification:** the committed 75-file `media_test/` corpus (25 JPEG, 25 one-page PDF, 25 H.264 clips) completes on the **Metal (MPS) vision tower**: 75/75, GPU/CPU oracle max |diff| 1.08e-05, 486 MiB peak, 24,174 media tokens. The pinned Qwen 3.8 sidecar (333 BF16 tensors, sha256 `6eb9e554…` as deployed) is shape-checked against the checkpoint's `vision_config`; serving advertises input modalities, accepts bodies above 128 KiB, bounds image decode, and re-encodes a clip AVFoundation refuses. Media compute fails closed without Metal. See [media input qualification](2026-12-08-media-input-qualification.md).

- Published source: `main`; production code includes the decode fix (`eba753fa`), capture instrumentation (`9676ca14`), ANE artifact-index/backend registry hook (`14fe46c7`/`988d3483`), ring tracing (`e1c36c10`), and opt-in failed-`sendto` packet-kind tracing (`TTDD_TB4_TRACE_IO=1`). Results below retain the exact revision that produced each measurement.
- Deployed node executable: `~/Downloads/TTDD/bin/ttdd` from receipt commit `a036d869`, SHA-256 `e0782185733b686b08a0e927731ac438ea2b9304642b14503460521c92d86548`, on all four nodes with matching receipt. It is the pipelined raw-L2 transport build with the adopted 2,880-slot cache, plus the `eba753fa` decode, capture instrumentation, and `2845feb2`/`80b84f56` hardening; it reproduces the exact frozen 5/5 reference gate (`gate-cap2880-release`) and the production K=0 ledger (`ledger-cap2880-release-k0`, 3.433 tok/s, 4,584 MiB/node, zero swap). The 2,560 build is retained as `bin/ttdd-l2-02be`, the prior pipelined build as `bin/ttdd-l2-fc9d`, the first L2 release as `bin/ttdd-l2-44cae8`, the UDP build as `bin/ttdd-udp-b6c8`; older builds remain as `bin/ttdd-9676`/`bin/ttdd-eba753fa`.
- Milestones **M0, M1, M2, M3, and M4 are 100% complete** under their recorded Phase A gates. M5 is active.
- All base packages, BF16 MTP overlays, and Q4 MTP expert overlays are deployed and verified on `node1`–`node4`.
- The cluster has a validated TB4Net ring, zero host swap, and no stray workloads in the latest qualification snapshot.
- The remaining product gate is sustained **≥20.0 decode tok/s at 32K**, with verified correctness, zero swap, and ≤5,120 MiB (5,368,709,120 bytes) physical footprint on every node in the same configuration. This 32K single-stream gate is not yet met on the 4-way TP path (`3.433 tok/s` in the earlier `a036d869` ledger; **2026-12-07 single-stream TP4 update (`10e2625d`):** dual-stride `544/816 KiB` uncompressed `GlobalExpertCache` + `expertSlab` + `PrefetchStagingPool` partitioning at the default `--cache-capacity 3700` → **`4,440` cached slices/node** reaches **`10.747 tok/s` mean / `10.890 tok/s` peak full decode** and **`11.094 tok/s` mean / `11.219 tok/s` peak `warm16`** (`11.280 tok/s` at `cap=3780`), `294–306 ms` prefix-hit TTFT, `0` swapouts across 12/12 node-runs, `phys_footprint = 4,989–5,095 MB ≤ 5,120 MiB`, and 21/21 exact 128-token SHA + exact 5/5 `[3709, 5513, 4961, 328, 248044]` gate; see [single-stream 10+ tok/s campaign ledger](2026-12-06-single-stream-10tok-campaign.md)). **2026-12-05 Plan V4 update:** a new full 48-layer, 4-stage lossless exact-Q4 pipeline-parallel engine (`ttdd run-pipeline-q4`, deployed as `~/Downloads/TTDD/bin/ttdd-pp`, SHA-256 `0a8a8fc1…`) over TB4Net raw L2 reaches **51.73 aggregate decode tok/s** (`48.31–51.73 tok/s` over 48 sustained steps / 1,056 completed tokens at `88` streams / `B=22`, `500` slots; `49.62 tok/s` at `B=20` / `560` slots; `46.49 tok/s` at `B=16` / `680` slots) with **exact 5/5 parity `[3709, 5513, 4961, 328, 248044]`** on all 4 ranks, peak RSS **≤5,107 MiB/node**, and **0 B** new swap (`max-seq 32`; 32K and `ttdd serve` integration remain follow-up work). See [Plan V4 51.73 tok/s report](2026-12-05-plan-v4-pipeline-50tok.md). The ring is **not** the blocker: TB4Net raw L2 takes only `1.5%` (`0.18 s / 11.4 s`) of pipeline wall time.

## Qualified production evidence

| Gate | Current evidence |
| --- | --- |
| K=0 distributed decode | **2.392 warmup-excluded tok/s** on instrumented fixed-main `a65d519f` (SHA-256 `bb9eae5a4daeadbbb3274321ac177bb8ba5695e6484d8c886f0d7e3951bb15ed`), 256-token prompt, 47/47 measured steps on every rank, `windowComplete: true`, 64 identical tokens/rank, no `TB4IO`/runtime errors (`ledger-warm-window-a65d519f-1`). This is the current K=0 baseline, not a 32K/final qualification. The 2.789 tok/s ledger and interim 1.886/2.215 tok/s points are historical/pre-baseline |
| K=0 memory | **4,070 MiB/node** maximum (4,267,920,960 bytes), `0 B` swap, zero new swap-out pages in the current `a65d519f` ledger. The earlier 3,391 MiB figure is pre-fix history |
| GPU time | **128.8 ms/tok** in the qualified K=0 ledger |
| NVMe | Metal Fast Resource Loading with `MTLIOCommandQueue` (`c27ce796`); **92.0 ms/tok**, 19% lower than the prior ledger |
| TB4Net | Isolated 96 × 10,240-byte ring schedule: **80.9 ms/tok**, zero errors/retransmits |
| Reference correctness | Unsharded 48-layer capture and four-node execution match **5/5 tokens through EOS**: `[3709, 5513, 4961, 328, 248044]` (`eba753fa`). Historical caveat: between `c797802e` and `eba753fa` the distributed decode diverged at the third token; the earlier passing figures came from pre-fusion binaries (`0d99dd7b`/`c6cb0276`), not the `7fd3e395`/`c27ce796` runtimes. See [token-3 regression fix](2026-12-03-token3-regression-fix.md) |
| KV8 | 3/3 qualification tests on node1; cosine >0.9999, exact tested argmax, 102 MiB/node at 32K versus 256 MiB FP16 |
| Checkpoint/recovery | Live four-rank `--checkpoint-interval` and `--resume-from-journal`; bit-identical continuation, `prefillSeconds: 0`, `0 B` swap |
| OpenAI service | 41 focused service/watchdog tests; live non-stream/SSE/chat, idle survival, worker-failure 500/503, restart HTTP 200, zero swap (`684a3401`) |
| Integrated tests | `eba753fa` source-free node4 suite (`test-bundles/hcfix-verify`): **445 behavioral tests executed, 0 behavioral failures** (RuntimeTests 262 with 18 skips, Packer 82, MetalBackend 28, TB4Net behavioral 23, Core 13, Package 22, Transport 15); the four CPU-reference compute classes and two MacBook-only source-inventory cases remain excluded by policy |

These results close the Phase A correctness/resource/runtime scopes tracked by M1–M4. They do not constitute the final sustained 32K ≥20 tok/s release qualification.

### Decode cost model and 20 tok/s feasibility — 2026-12-04

Decode-only telemetry (reset after prefill, `TTDD_GPU_PROFILE=1`) attributes the pre-L2 2.427 tok/s baseline (420.7 ms/token, diagnostic binary `7f580038…` from `3d872d1d`): command-buffer wall 165.8 ms (GPU 98.2, host/launch 67.5) over 156.5 waits/token; demand-only expert NVMe 84.1 ms; the then-UDP ring adapter 82.7 ms (**0.862 ms p50 per collective**); remaining 88.1 ms. GPU phases: QSA score 30.2, GDN fused 28.6, HC router 19.2, routed MoE 11.3 ms. Pure GEMV math is only ~18–20 ms/token at 67–90 GiB/s, so dispatch/round-trip latency dominates.

**The ring is now raw L2 and the ring is not the blocker.** The UDP adapter and UDP bulk shim were removed; `Sources/TB4NetC/TB4NetMessageChannel.c` uses BPF/EtherType `0x88B5` with the permanent NIC MAC table, and no TCP/UDP touches the ring (TCP is model download only). The channel sends START+DATA without waiting for READY and waits only for the integrity DONE; late peers are handled by deadline-bounded START retry with one DATA replay. On the same prompt/configuration the diagnostic L2 binary produces the exact frozen 5/5 gate on all four ranks and **3.091 tok/s** (47/47 window, exact 64 tokens, 4,073 MiB/node, zero swap), **+27.4%** over 2.427. The L2 channel measures **~0.44 ms p50 per collective** (~42 ms/token) versus 0.180–0.257 ms raw RTT. The dominant gaps are still GPU 98.2 ms, host/launch 67.5 ms, expert NVMe 84.1 ms (~78 ms floor at 1.62 GiB/s/node), and 88.1 ms other; 20 tok/s (50 ms/token) requires ~4× less GPU/host work and amortized expert I/O. Predictive prefetch was re-tested and rejected: at depth 6 it produced 17,484 predictions but **0 scheduled reads** because predicted routes are already resident, while the misses are unpredicted; the A/B was slower in both pairs (mean −0.1076 tok/s). Demand-only stays. Transport details and evidence: [L2 transport](2026-12-04-l2-transport.md).

### Cache capacity — 2026-12-04

The seven-run interleaved A/B on the attested hardened binary (`b6c8f12b…`, receipt `404faa53`) showed **3,200 slots loses**. A later refinement adopted **2,720** (both pairs: +0.269/+0.226 tok/s) and then **2,880 slots** (both pairs: +0.095/+0.093 tok/s); 2,880 is the current production default. All pairs had exact output, zero swap, and stayed under the 5,120 MiB cap. All three B−A decode deltas are negative beyond the fresh decision span: −0.0424 (−1.82 %), −0.2287 (−9.30 %), and −0.2003 (−8.52 %) tok/s, mean **−0.1571 tok/s** against a 0.1421 tok/s span. B cuts `experts.load` by 2.26–2.90 s in every pair but adds 765 MiB/node and never improves throughput. Every run has exact frozen 64-token output, 47/47 measured steps, zero swap, and ≤5,120 MiB/node. Evidence: `cache-capacity-ab-b6c8-1796356876-report.md` and `-summary.json`; the earlier `9676ca14` attempt remains incomplete history.

## M5 implementation state

### MTP execution

The full 31-tensor BF16 MTP layer executes on GPU, with transactional K=1 rollback, grouped per-stream PreFC normalization, prompt-state prefill, QSA/raw-index/PLE rollback fixes, and reusable/autoreleasepool memory management. A qualified K=1 resource run reached **3,355.9 MiB/node** with zero swap.

The Q4 MTP expert store reduces expert I/O by 3.56× and produces approximately **26.3 ms/draft token**. Paired Q4 and `TTDD_MTP_NO_Q4=1` BF16 runs emitted identical draft tokens, so Q4 quantization is exonerated.

**Warm 256-token K=1 acceptance is now measured at 20/42 (47.6%) on `a65d519f` (`mtp-warm-k1-a65d519f-1796316650763257000`); on the pipelined L2 release K=1 measures 1.395 tok/s (20/42, exact 64 tokens, zero swap), still below K=0.** All four ranks emit the exact same 64 tokens as the K=0 baseline, complete 47/47 measured steps, use zero swap, and peak at 4,302,196,336 bytes (~4,103 MiB/node). The matched 2,240-slot sweep now measures K=0 at **2.273/2.386 tok/s**, K=1 at **1.083 tok/s** (20/42 accepted), K=2 at **1.055 tok/s** (23/79), and K=3 at **0.912 tok/s** (23/118), all with exact identical 64-token outputs, complete windows, and zero swap. K=0 is fastest; no MTP acceleration is shown. The earlier 1.894 tok/s 1,536-slot K=1 point is retained only as a cache-capacity data point, not as a like-for-like comparison. The earlier 1/9 pre-fix and 0/4 fixed short-gate figures are historical and did not characterize warm-context acceptance. The prior acceptance figures were taken while the third-token divergence was live, so they do not characterize the corrected decode. Precision cleanups keep BF16 source weights exact, use FP16 activation boundaries, retain FP32 router logits, and apply selected-top-k normalization with FP16 route weights. The zero-centred `BF16(weight + 1)` norm fold was the first confirmed first-forward correction; its focused suites pass 31 tests on node1. Generic-prefill arithmetic now keeps gate/up accumulations raw through SwiGLU, reduces routed outputs in FP32 before one FP16 store, divides HC after summing streams, and converts embedding rows to FP16 before normalization. The state scope restores the correct rejection prefix, performs the accepted K=1 no-head commit, and counts terminal matches directly. The current arithmetic/state scope passes 78/78 tests on node2 and preserves physical outputs with zero swap; warm acceptance is now shown, but useful acceleration is not yet shown. K=1 preserves the exact reference target sequence on `eba753fa` (`rel-k1-*`); matched K=2/K=3 runs now also preserve exact output and stay within the memory cap but are slower than K=0/K=1. These are short-run resource/correctness checks, not useful acceleration or final qualification. No ≥20 tok/s result is claimed.

### GPU, NVMe, and scheduling

Completed work includes one-CB GDN fusion, fused QSA/HC operations, batched Q8/Q4 MoE, shared-expert/NVMe overlap, preallocated scratch buffers, Metal I/O expert streaming, and autoreleasepool memory control. Speculative SSD prefetch was disabled in the current profile after measured contention; its earlier gains are historical evidence, not the current configuration. The cache-reservation undo-log candidate was rejected and reverted after interleaved A/B: old 2.294/2.414/2.393 tok/s versus new 2.398/2.259 tok/s, with the paired direction reversing (+1.86%, −6.02%). It passed correctness review but produced no reproducible speedup (`cache-ab-r2-summary.json`).

Reaching 20 tok/s requires both useful MTP acceptance and further reduction/overlap of GPU, NVMe, ring, and host overhead. Isolated hardware ceilings are not end-to-end results.

### ANE prefill with approved Metal exemptions

`ANEPrefillEngine` provides strict `MLComputePlan` ANE placement checks, package binding, and stage registry support. Artifact-index loading and the fail-closed backend hook are implemented (`14fe46c7`/`988d3483`). The batched prefill path now substitutes `hcMLPUp` and `moeRouterGate` when a registry is installed and prefill activation is enabled; activation is scoped to prefill and does not enable ANE in decode or MTP. Registry-present/inactive execution is bit-identical to Metal, while the ANE-enabled HC/router integration test passes within the unchanged FP16 tolerance. QSA, GDN, and attention-HC hot paths remain separate work. Shared-expert gate/up substitution is also qualified on node1 for two tokens with Metal down and nonlinears unchanged (`benchmark/results/2026-12-04/ane-shared-gate-up.json`); the shared-DOWN ANE graph remains unqualified, Metal DOWN is now owner-approved, and composed shared-expert integration remains open.

Eighteen distinct linear stages have zero-mismatch ANE evidence: six QSA, five GDN, two HC-up, two router/gate, shared-expert UP, and routed-expert gate/up. Fourteen were established on node4; standalone `gdnInProjA` and `gdnInProjB` add direct zero-mismatch evidence on node2, rank 1, layer 0. Routed gate/up add 0/1,536-mismatch evidence each on node1, rank 0, layer 0, expert 0; routed DOWN fails strict placement, and fixed-shape HC SiLU-scale is CPU-assigned (`benchmark/results/2026-12-04/ane-routed-q4.json`, `ane-silu-scale.json`). A/B artifacts were converted and schema-validated for ranks 0–3, and all four ranks now have direct zero-mismatch numerical qualification with deterministic repeated and padded-partial outputs (`benchmark/results/2026-12-04/ane-gdn-aux-all-ranks.json`). A/B have no production integration and do not qualify composed GDN. Strict A/B registry loading passes 2/2 partitions on every rank (`benchmark/results/2026-12-04/ane-gdn-aux-loader.json`). The production pipeline still emits **15 artifacts per rank** because both layer-0 and layer-3 routers are packaged; all four nodes load 15/15 with strict placement, schema, and digest validation (`benchmark/results/2026-12-04/ane-registry-load-15.json`). HC-up uses two separately padded 2,048-column halves, and routers use high+residual weights with duplicated 2,560-column inputs; both router layers pass 0/4,096 mismatches. The focused HC/router integration, nine `DistributedBackendTests`, five ANE engine tests, and the full policy-compliant **268-test RuntimeTests selection** pass on node4 (`benchmark/results/2026-12-04/ane-hotpath-integration.json`). An experimental GDN/QSA/attention-HC integration was **rejected and reverted**: direct high+residual projections passed their Metal oracles, but composed two-token GDN produced four out-of-tolerance outputs and QSA produced 22 assertion failures, including strict score errors. Four-way split-K worsened every tested projection and introduced an index-Q mismatch. The reverted candidates remain unqualified and cannot be reused as composed evidence (`benchmark/results/2026-12-04/ane-attention-composed-negative.json`). On **2026-12-04 the owner explicitly approved all recommended narrow Metal placements**, resolving every owner-placement-decision blocker without changing tolerance or qualifying those failed compositions ([owner decisions](2026-12-04-ane-placement-decisions.md)). The earlier 14-artifact registry and CLI-loading evidence remains historical. Shared-expert DOWN still has the recorded strict-ANE placement failure `unqualifiedOperation("ios16.linear")`, and nonlinear RMSNorm, SwiGLU, and softmax probes remain CPU-assigned; the owner has now approved the exact Metal alternatives, not CPU compute. The owner-approved `hcAttnDown`/`hcMLPDown` Metal inline-Q8 exemption (`c9ef0455`) is unchanged. Qualified HC-up/router, shared-expert gate/up, and routed-expert gate/up remain on ANE; GDN A/B remain ANE-only pending composed gates. Composed correctness, fail-closed hot-path integration, and distributed 32K prefill parity, performance, memory, and zero-swap gates remain open. Production ANE integration is not complete.

### OpenAI-compatible service

`ttdd serve` now validates model and context bounds, preserves prompts up to 32K without silent truncation, renders the installed Qwen ChatML template, streams incremental detokenized SSE deltas, emits unique IDs/usage/finish reasons, propagates root/worker failures, and terminates midstream errors with one error event and `[DONE]`. HTTP parsing enforces Content-Length, read deadlines, complete writes, and bounded errors. Source-free node1 bundles pass **41 focused tests**: 14 server, 7 transport/tokenizer, 10 serve/control, and 10 existing watchdog tests. The pinned `eecb863f` four-rank service passes live non-stream completions, incremental completion/chat SSE, bounded invalid requests, idle survival beyond the active timeout, controlled worker-failure HTTP 500/readiness 503, and a clean restart with HTTP 200. Zero swap remained on every node. Evidence is in `benchmark/results/2026-12-02/openai-service-live.json`; test processes were removed after qualification.

## ANE prefill placement decisions (owner)

### HC-down exemption — 2026-12-03

The HC attention-down and MLP-down `input_mix_weight_down` projections cannot reach zero-mismatch on the M2 ANE under the frozen FP16 tolerance without relaxing a rule; on-device study (see [ANE prefill report](2026-12-02-ane-prefill.md), commit `268d3800`) pins the residual to ANE `ios16.linear` internal accumulation, not weight precision. **The owner decided these two graphs run on the production Metal inline-Q8 path, which already matches the oracle exactly.** This narrow, evidence-backed amendment remains scoped to exactly `hcAttnDown`/`hcMLPDown`; it did not authorize any other fallback. The additional explicit exemptions on 2026-12-04 are listed separately below.

### Expanded narrow exemptions — 2026-12-04

**The owner explicitly approved all recommendations in the [ANE placement decision record](2026-12-04-ane-placement-decisions.md). Every owner-placement-decision blocker is resolved.** The complete approved Metal boundary is:

- existing `hcAttnDown` / `hcMLPDown` inline-Q8;
- composed GDN `gdnInProjQKV` / `gdnInProjZ` / `gdnOutProj`;
- all six composed QSA projections: `qsaQProj`, `qsaKProj`, `qsaVProj`, `qsaOProj`, `qsaIndexQ`, and `qsaIndexK`;
- QSA score normalization/softmax, selection, and attention state;
- shared-expert DOWN (`moeSharedDown`) and routed-expert Q4 DOWN;
- grouped RMSNorm, HC SiLU-scale, SwiGLU, and routing softmax;
- GDN recurrence and PLE-row state.

Qualified HC-MLP-up and layer-0/layer-3 routers, shared-expert gate/up, and routed-expert gate/up remain on ANE. `gdnInProjA/B` remain ANE-only and require composed qualification before hot-path integration; their direct passes do not satisfy that gate. Every non-exempt ANE operation still requires strict `MLComputePlan` `.neuralEngine` placement and fail-closed missing-artifact behavior.

**CPU compute, tolerance changes, blanket Metal fallback, and decode/MTP ANE activation are explicitly forbidden.** `ReferenceTolerance.fp16` remains unchanged. These decisions authorize placement only: composed numerical correctness, exact routes/selections/PLE rows/state equivalence, deterministic repetition, hot-path integration, and distributed 32K parity/latency/memory/zero-swap gates remain open. Only HC-MLP-up/router and shared-expert gate/up have the limited hot-path integration evidence described above; production prefill integration is not complete.

## Remaining execution order

1. Profile and reduce the measured K=0 GPU, NVMe, ring, and host costs with paired, output-invariant A/Bs. The cache-reservation undo log was rejected and reverted after paired directions reversed, so it receives no performance credit. The 3,200-slot capacity was rejected on 2026-12-04 (all three deltas negative, mean −0.1571 tok/s), so 2,240 slots stays. The matched 2,240-slot sweep is complete: K=0 is fastest at 2.273/2.386 tok/s versus K=1 1.083, K=2 1.055, and K=3 0.912. Retain only reproducible zero-swap wins toward ≥20 tok/s and do not reopen the resolved pre-FC sidecar investigation.
2. Treat MTP as an optimization target only if draft/verification overhead can be reduced enough to beat K=0; useful acceptance alone is not a speedup claim.
3. Execute the M5-4 plan using the owner's resolved 2026-12-04 placement decisions: implement only the exact approved Metal exemptions, preserve ANE for every non-exempt stage, then complete composed correctness, fail-closed hot-path interception, artifact deployment, and distributed 32K parity/performance/resource gates. Do not activate ANE in decode or MTP.
4. Replace the UDP ring adapter with the TB4Net L2 dual-channel transport (no TCP/UDP; 2-hop equals 1-hop), then reduce measured GPU/host dispatch overhead and amortize expert I/O; only then re-measure the 20 tok/s gate. Build/attest/deploy final current `main` with zero swap and ≤5,120 MiB/node. The ring is not the speed blocker ([cost model](2026-12-04-decode-cost-model.md)).

## Operational boundaries

- The MacBook is for editing, conversion/packing, and building only. New tests, inference, capture, and benchmarks run only on nodes under `~/Downloads/TTDD`.
- Production inference and compute tests use GPU/Metal, Metal I/O, or ANE as appropriate. CPU-only tests are restricted to CPU-only manifest, protocol, transport, CLI, state, and tokenizer code. The 445-pass runtime selection explicitly excludes `UnshardedComposedOperatorTests`, `UnshardedFP16ReviewTests`, `UnshardedMathTests`, and `UnshardedPrefillTests` because they execute the CPU reference engine. An earlier unfiltered debug run entered those classes and was stopped; it is not counted as a valid integrated pass.
- TB4Net is the sole production transport. Do not modify `Vendor/TB4Net/`; no TCP/Wi-Fi/LAN/USB fallback is permitted.
- Do not edit the human-owned root `README.md` or remove the MacBook `models/` directory. Owner-managed model cleanup follows the ≥20 tok/s result.
- Before every distributed run, verify all four consoles, ring peers, fans, Tailscale, Wi-Fi/default route, memory/swap, and live processes. Never run degraded on three nodes.
- Commit completed, reviewed, tested scopes to `main`, then synchronize the wiki tracker and status pages.

## Open diagnostics

- **Intermittent `ioFailed(49)` is root-caused and physically recovered (`2845feb2`).** Fatal 88-byte START packets coincided with the bound source address disappearing from `getifaddrs` (`present=0`); DONE errors on another rank were recoverable. The fix retries only `EADDRNOTAVAIL` with a condition-variable wait that releases the channel mutex, rechecks close and the monotonic deadline, and preserves all other errno mappings and successful-send overhead. A later K=2 attempt also exposed transient `EHOSTUNREACH(65)` with `present=1`; the same bounded predicate now covers that route-loss errno after a dedicated red/green test. All **30 behavioral TB4Net tests pass**, including transient/persistent loss, route loss, close interruption, and non-retryable errors; independent re-review found no remaining Critical/Important issues for the mutex/deadline implementation. Four physical four-rank runs completed exact 64-token outputs, complete windows, and zero swap. In run 4, node2 naturally logged `START errno=49` with `present=0` and still completed, directly proving physical recovery. Reports are archived as `ring-retry-2845feb2-{1..4}-rank{0..3}.json`; earlier failure evidence is `ring-iofailed49-a65d519f.json`. Never terminate ranks mid-run; let the watchdog complete coordinated abort and run preflight before distributed work.
- **The real reduced-TT first-draft capture exists and its attribution is closed.** The qualified fixed-decode target residual was fed through the validated reduced install. Branch decomposition showed TTDD's pre-FC fusion faithful to the original BF16 weights; the divergence belongs to the reduced TT sidecar and is not a TTDD convention bug (`3a81a5e8`). Both isolated draft tokens still miss target `5513`, so this golden validates plumbing only and is not an acceptance oracle. Warm 256-token K=1 acceptance is measured at 20/42 (47.6%) with exact K=0 output, but useful MTP acceleration remains unproven.

## Historical evidence

The original token regression, GDN arithmetic correction, and early short-run resource failures are preserved in [four-node qualification](2026-12-02-four-node-qualification.md) and [GDN arithmetic evidence](2026-12-02-gdn-arithmetic.md). Those documents explain the debugging history; their old open-status banners are superseded by this page.

## Ring kill-hygiene (2026-12-03, resolved diagnostic)

The "batched-prefill deadlocks" of `mtpwarm-1796297576` and `ledger-ledgerrun1`
were reproduced away by a traced rerun that completed cleanly (`d0144e9d`):
both prior attempts ran on a ring whose sequence state had been corrupted by
**hard-killing ranks of an earlier run** (`pkill` during collectives). After an
abort, `DistributedCoordinatedTransport.current()` reconnects a fresh ring with
sequence IDs reset to 1 while peers may retain old numbering, which wedges the
next distributed run in `recvFrame` waits. Operating rule: never `pkill` ranks
mid-run; let the whole-execution watchdog fire (it performs the coordinated
abort), and run the `tools/reference_gate.sh` pre-flight before any batched or
long-prompt work. `TTDD_RING_TRACE=1` (`e1c36c10`) captures per-collective
(type, layer, seq) orderings for future incidents.

## MTP K=1 overhead decomposition (2026-12-04, from `matched-2845feb2-*`)

Per-step wall time: K=0 decode ≈ 451 ms/step (28.9 s / 64 single-token steps);
K=1 verify ≈ 1500 ms/step (63.0 s / 42 two-token steps). GPU-side phase ledgers
grow only ~31% (token-steps 64→84), e.g. `gdn.fused` 16.6→22.5 s. That leaves
≈1.0 s/verify-step of non-GPU overhead (ring wait, host marshalling, snapshot/
rollback, cache churn) that the timing ledger does not attribute. The draft
itself is small (3.0 s for 42 drafts ≈ 72 ms). This ~1 s/step is the primary
target for useful MTP acceleration: with 20/42 accepted, K=1 must get under
~906 ms/step just to match K=0, i.e. cut the non-GPU overhead by ~40%.
Next discriminator: TTDD_RING_TRACE-instrumented K=1 verify run to attribute
the unaccounted time per collective vs host.
