# TTDD current implementation and qualification status — 2026-12-02

This is the authoritative current-state page. Revision identifiers pin each result. Dated A/B, design, and benchmark documents remain historical evidence; this page supersedes their old status banners. **2026-12-03 update:** the third-token decode regression was fixed in `eba753fa`; see [token-3 regression localization and fix](2026-12-03-token3-regression-fix.md).

## Current snapshot

- Published implementation source: `main` at `eba753fa` (decode-parity fix over the `684a3401` tested implementation; intervening commits were test/docs-only).
- Deployed node executable: `~/Downloads/TTDD/bin/ttdd` from `9676ca14`, SHA-256 `128f0f2e26a7419e495c31b7326ee81486fd12e1632c6b4843eb2c4f2b87495d`, on all four nodes with matching receipt. It is the `eba753fa` decode plus the `--dump-target-hidden`/`--dump-mtp-draft-fields` capture flags (with pre-FC branch split) and reproduces the exact frozen 5/5 reference gate (`gate-final-9676`); the `eba753fa` build is retained as `bin/ttdd-eba753fa`.
- Milestones **M0, M1, M2, M3, and M4 are 100% complete** under their recorded Phase A gates. M5 is active.
- All base packages, BF16 MTP overlays, and Q4 MTP expert overlays are deployed and verified on `node1`–`node4`.
- The cluster has a validated TB4Net ring, zero host swap, and no stray workloads in the latest qualification snapshot.
- The remaining product gate is sustained **≥20.0 decode tok/s at 32K**, with verified correctness, zero swap, and ≤5,120 MiB (5,368,709,120 bytes) physical footprint on every node in the same configuration. This gate is not met.

## Qualified production evidence

| Gate | Current evidence |
| --- | --- |
| K=0 distributed decode | **2.789 tok/s**, `QUALIFIED: True`, 1-CB `precise::exp`/`precise::log` GDN fusion (`7fd3e395`). Ledger measured on the pre-fix decode. First post-fix data point (`d0144e9d`, trace-rank\*): **1.886 tok/s decode at 256-token context**, prefill 77.5 s/256 tokens, ~4,040 MiB/node, cross-rank identical output; a 64-token warmup-excluded ledger rerun is still required before publishing the new baseline |
| K=0 memory | **3,391 MiB/node** peak, `0 B` swap, zero new swap-out pages |
| GPU time | **128.8 ms/tok** in the qualified K=0 ledger |
| NVMe | Metal Fast Resource Loading with `MTLIOCommandQueue` (`c27ce796`); **92.0 ms/tok**, 19% lower than the prior ledger |
| TB4Net | Isolated 96 × 10,240-byte ring schedule: **80.9 ms/tok**, zero errors/retransmits |
| Reference correctness | Unsharded 48-layer capture and four-node execution match **5/5 tokens through EOS**: `[3709, 5513, 4961, 328, 248044]` (`eba753fa`). Historical caveat: between `c797802e` and `eba753fa` the distributed decode diverged at the third token; the earlier passing figures came from pre-fusion binaries (`0d99dd7b`/`c6cb0276`), not the `7fd3e395`/`c27ce796` runtimes. See [token-3 regression fix](2026-12-03-token3-regression-fix.md) |
| KV8 | 3/3 qualification tests on node1; cosine >0.9999, exact tested argmax, 102 MiB/node at 32K versus 256 MiB FP16 |
| Checkpoint/recovery | Live four-rank `--checkpoint-interval` and `--resume-from-journal`; bit-identical continuation, `prefillSeconds: 0`, `0 B` swap |
| OpenAI service | 41 focused service/watchdog tests; live non-stream/SSE/chat, idle survival, worker-failure 500/503, restart HTTP 200, zero swap (`684a3401`) |
| Integrated tests | `eba753fa` source-free node4 suite (`test-bundles/hcfix-verify`): **445 behavioral tests executed, 0 behavioral failures** (RuntimeTests 262 with 18 skips, Packer 82, MetalBackend 28, TB4Net behavioral 23, Core 13, Package 22, Transport 15); the four CPU-reference compute classes and two MacBook-only source-inventory cases remain excluded by policy |

These results close the Phase A correctness/resource/runtime scopes tracked by M1–M4. They do not constitute the final sustained 32K ≥20 tok/s release qualification.

## M5 implementation state

### MTP execution

The full 31-tensor BF16 MTP layer executes on GPU, with transactional K=1 rollback, grouped per-stream PreFC normalization, prompt-state prefill, QSA/raw-index/PLE rollback fixes, and reusable/autoreleasepool memory management. A qualified K=1 resource run reached **3,355.9 MiB/node** with zero swap.

The Q4 MTP expert store reduces expert I/O by 3.56× and produces approximately **26.3 ms/draft token**. Paired Q4 and `TTDD_MTP_NO_Q4=1` BF16 runs emitted identical draft tokens, so Q4 quantization is exonerated.

**MTP acceptance was 1/9 on the pre-fix decode and is 0/4 re-measured on the fixed `eba753fa` short gate; it remains unqualified.** The prior acceptance figures were taken while the third-token divergence was live, so they do not characterize the corrected decode. Precision cleanups keep BF16 source weights exact, use FP16 activation boundaries, retain FP32 router logits, and apply selected-top-k normalization with FP16 route weights. The zero-centred `BF16(weight + 1)` norm fold was the first confirmed first-forward correction; its focused suites pass 31 tests on node1. Generic-prefill arithmetic now keeps gate/up accumulations raw through SwiGLU, reduces routed outputs in FP32 before one FP16 store, divides HC after summing streams, and converts embedding rows to FP16 before normalization. The state scope restores the correct rejection prefix, performs the accepted K=1 no-head commit, and counts terminal matches directly. The current arithmetic/state scope passes 78/78 tests on node2 and preserves physical outputs with zero swap, but useful acceptance is not yet shown. K=1 preserves the exact reference target sequence on `eba753fa` (`rel-k1-*`); K=2/K=3 resource checks remain from the pre-fix binary pending re-measurement. These are short-run resource/correctness checks, not useful acceleration or final qualification. No ≥20 tok/s result is claimed.

### GPU, NVMe, and scheduling

Completed work includes one-CB GDN fusion, fused QSA/HC operations, batched Q8/Q4 MoE, shared-expert/NVMe overlap, preallocated scratch buffers, Metal I/O expert streaming, and autoreleasepool memory control. Speculative SSD prefetch was disabled in the current profile after measured contention; its earlier gains are historical evidence, not the current configuration.

Reaching 20 tok/s requires both useful MTP acceptance and further reduction/overlap of GPU, NVMe, ring, and host overhead. Isolated hardware ceilings are not end-to-end results.

### ANE-only prefill

`ANEPrefillEngine` provides generalized fixed-shape projection descriptors, strict `MLComputePlan` neural-engine placement checks, package binding, and a registry across QSA/GDN/HC/MoE stage names. Its focused tests pass 3/3.

Thirteen linear stages now have real compiled-model ANE qualifications on node4: six layer-3 QSA, three layer-0 GDN, two HC-up, and two router/gate projections. The exporter covers contiguous/sparse rows, columns, pairwise replicas, and complete replicas; every qualified stage has zero mismatches and ANE-only `ios16.linear`. HC-up uses measured padding plus high+residual FP16 weights. **HC attention-down (3/2,560) and MLP-down (1/2,560) remain unqualified under the unchanged tolerance, with the same failures against the production Metal oracle.** A follow-up placement probe on node4 (`tools/ane_add_probe.py`, evidence `benchmark/results/2026-12-03/ane-prefill/node4-add-tree-placement.json`) shows elementwise **`add` and multiple `ios16.linear` ops all place on the Neural Engine**, so the stream-partitioned reformulation (four shorter per-stream dots summed by an ANE add tree, avoiding the previously CPU-assigned `slice_by_index`) is planner-viable and is the next experiment; its numerical parity against both oracles is still unmeasured. Node3 placement tests pass 7/7 and focused engine tests pass 3/3. A numpy
FP16-tree accumulation study (`.runtime` prototype) for the stream-partition
idea overestimated the device error ~4× (predicted 12/2560 vs the measured
3/2560) and did not reduce the violation count, confirming the real `ios16.linear`
accumulates above FP16 and that **any HC-down reformulation's parity must be
measured on the physical ANE, not predicted off-device**. Packed-expert access,
nonlinear/state graphs, registry integration, and distributed 32K prefill
parity/performance remain open. **Production prefill is not yet ANE-only; CPU/GPU fallback does not satisfy M5-4.**

### OpenAI-compatible service

`ttdd serve` now validates model and context bounds, preserves prompts up to 32K without silent truncation, renders the installed Qwen ChatML template, streams incremental detokenized SSE deltas, emits unique IDs/usage/finish reasons, propagates root/worker failures, and terminates midstream errors with one error event and `[DONE]`. HTTP parsing enforces Content-Length, read deadlines, complete writes, and bounded errors. Source-free node1 bundles pass **41 focused tests**: 14 server, 7 transport/tokenizer, 10 serve/control, and 10 existing watchdog tests. The pinned `eecb863f` four-rank service passes live non-stream completions, incremental completion/chat SSE, bounded invalid requests, idle survival beyond the active timeout, controlled worker-failure HTTP 500/readiness 503, and a clean restart with HTTP 200. Zero swap remained on every node. Evidence is in `benchmark/results/2026-12-02/openai-service-live.json`; test processes were removed after qualification.

## ANE-only prefill design decision (2026-12-03, owner)

The HC attention-down and MLP-down `input_mix_weight_down` projections cannot
reach zero-mismatch on the M2 ANE under the frozen FP16 tolerance without
relaxing a rule; on-device study (see [ANE prefill report](2026-12-02-ane-prefill.md),
commit `268d3800`) pins the residual to ANE `ios16.linear` internal accumulation,
not weight precision. **The owner decided these two graphs run on the production
Metal inline-Q8 path (which already matches the oracle exactly), while every
other prefill linear projection remains ANE-only.** This is a narrow,
evidence-backed amendment to the "no GPU fallback" rule, scoped to exactly
`hcAttnDown`/`hcMLPDown`; all other M5-4 ANE requirements (packed-expert access,
nonlinear/state graphs, registry integration, 32K parity/limits, and the strict
`MLComputePlan` `.neuralEngine` placement gate for ANE stages) still stand.
Production prefill is still not ANE-integrated (this work is future M5-4); the
decision governs that integration.

## Remaining execution order

1. Generate, compile, deploy, and integrate every required ANE prefill partition; fail on any non-ANE executable operation.
2. Run a fresh current-main integrated suite, including the now-qualified live OpenAI service scope.
3. Produce the reduced TT first-draft capture and diagnose the MTP draft convention against TT's acceptance reference; prove useful lossless K=1 on the fixed decode (`eba753fa`: K=1 preserves the exact target sequence, 0/4 accepted in the short gate), then K=2/K=3.
4. After product completion, reduce synchronous Metal/host overhead and retain only paired, output-invariant release wins.
5. Build/attest/deploy final current `main`, then pass sustained 32K qualification at ≥20.0 tok/s with zero swap and ≤5,120 MiB/node in that same configuration.

## Operational boundaries

- The MacBook is for editing, conversion/packing, and building only. New tests, inference, capture, and benchmarks run only on nodes under `~/Downloads/TTDD`.
- Production inference and compute tests use GPU/Metal, Metal I/O, or ANE as appropriate. CPU-only tests are restricted to CPU-only manifest, protocol, transport, CLI, state, and tokenizer code. The 445-pass runtime selection explicitly excludes `UnshardedComposedOperatorTests`, `UnshardedFP16ReviewTests`, `UnshardedMathTests`, and `UnshardedPrefillTests` because they execute the CPU reference engine. An earlier unfiltered debug run entered those classes and was stopped; it is not counted as a valid integrated pass.
- TB4Net is the sole production transport. Do not modify `Vendor/TB4Net/`; no TCP/Wi-Fi/LAN/USB fallback is permitted.
- Do not edit the human-owned root `README.md` or remove the MacBook `models/` directory. Owner-managed model cleanup follows the ≥20 tok/s result.
- Before every distributed run, verify all four consoles, ring peers, fans, Tailscale, Wi-Fi/default route, memory/swap, and live processes. Never run degraded on three nodes.
- Commit completed, reviewed, tested scopes to `main`, then synchronize the wiki tracker and status pages.

## Open diagnostics

- A K=0 profiling attempt on the pre-fix arithmetic build failed without a performance result: one rank received a secondary abort frame while expecting broadcast, another reported `ioFailed(49)`, and two reached the whole-run timeout. The ring was healthy afterward and no process survived. The TTDD message-channel adapter previously read ambient `errno` after C cleanup; it now captures the calling thread's actual I/O error and preserves open-time errors across destroy. Node2 passes all 23 behavioral TB4Net tests, including captured-error and duplicate-bind regressions; two source-inventory cases remain MacBook-only. The **instrumented retry on `684a3401` did not reproduce the fault** — the run completed with correct capture-path diagnostics (its token sequence was wrong for the now-fixed third-token regression). The initiating fault therefore has no reproduced trigger; this diagnostic stays open at reduced priority pending a fresh failure on the captured-errno path.
- Source-only MTP comparison is exhausted. `tools/tt-mtp-capture/` now provides the pinned-TT reduced converter, diagnostic overlay, capture executable, and strict artifact validator. Final local sources pass 12/12 tests on node4; both release products build for arm64, and the verified 2.82 GB reduced install preserves both full target Q8 tensors byte-for-byte. A real first-draft artifact still does not exist: the required 10,240-wide FP16 target residual for prompt `[100]` at boundary token `3709` must come from a qualified target run. Do not substitute zeros or unrelated activations, and do not infer correctness from proposal acceptance alone.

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
