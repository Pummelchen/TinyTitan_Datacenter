# TTDD V3 — measured design plan

## 1. Constraints and hardware envelope

Four Apple M2 Mac mini nodes (`node1`–`node4`), 8 GiB unified memory each, raw-L2 Thunderbolt-4 ring, `iogpu.wired_limit_mb=4480`, `iogpu.wired_lwm_mb=4224`. V3 should keep the proven 4 GiB wired arena + POSIX secondary cache envelope and never trigger swapouts.

Model: Mistral 5 Nano (`95.2B` total / `6.7B` active), 40 blocks (28 MoE, 4 dense FFN, 8 attention-only), top-10 routed experts + shared expert, `hidden=3072`, `latent=768`. V2 packed expert slices are TP4 rank slices (`1024` intermediate channels per rank of the original `4096`).

## 2. Measured component baseline (fresh 4-node runs)

See `MEASUREMENTS.md` for raw traces. Summary:

- Q8_G32 trunk linear: M=4 **14.69–14.80 ms** at **69.85–70.35 GB/s**; M=6 **16.15–16.19 ms** at **63.86–64.01 GB/s**; M=20 **35.47–35.51 ms** at **29.11–29.14 GB/s**.
- 28-layer MoE resident arena: M=6 **19.72–21.70 ms**; M=20 **43.92–44.75 ms**.
- Integrated 40-block Macro-CB: M=6 **52.20–52.59 ms**; M=20 **106.27–106.51 ms**.
- NVMe: isolated **1.54–1.58 GiB/s**, concurrent **1.53–1.59 GiB/s**, p50 slice latency **0.64 ms**, 544 KiB HOBBIT slices, 32-slice window.
- GPU copy pressure: **85.4–85.9 GiB/s**.
- Raw-L2 ring (10,004 collectives, 0 errors): M=1 **107.72–107.75 µs**, M=6 **142.96–142.97 µs**, M=20 **261.39–261.46 µs**; event sync **162–228 µs**.

## 3. Packing and distribution decision

### 3.1 Keep 4-way TP4 rank slicing

V1 and V2 already store rank-specific 1/4 channel slices of every routed expert. Verified on the four nodes: same file sizes, different contents (SHA-256 of node files differ). Do not replicate experts and do not switch to whole-expert ownership: both keep the same bytes per node or worsen load balance/communication, while the existing rank-sliced partial-routed-latent allreduce already works and is tested.

### 3.2 Remove duplicate records (V3 packer)

Per-node expert storage today (V2):

| Artifact | Bytes | Notes |
|---|---:|---|
| `experts_tail_v2.bin` | 7,985,954,816 | 14,336 HOBBIT slices × 557,056 B |
| `experts_hot_v2.bin` | 1,907,359,744 | 1,472 MXFP4 × 835,584 B + 1,216 HOBBIT × 557,056 B |
| **Total** | **9,893,314,560 B (9.214 GiB)** | includes duplicated hot/tail HOBBIT records |

V3 optimal deduplicated per-node set (one record per `(layer, expert, rank)` slice):

- 1,472 hottest experts in MXFP4 + remaining 12,864 in HOBBIT:
  `1,472 × 835,584 + 12,864 × 557,056 = 8,395,948,032 B = 7.819 GiB/node` (**−1.39 GiB/node, −15.1%**).
- All-HOBBIT alternative (maximum cache slots, quality must pass): `14,336 × 557,056 = 7,985,954,816 B = 7.438 GiB/node` (**−1.78 GiB/node, −19.3%**).

V3 packer layout: `experts_v3.bin` plus a compact directory `(layer, expert, rank) → (format, offset, byteCount)`; no duplicate writes. Keep MTP expert slices (`512` HOBBIT records = 272 MiB/node) for the proven fast MTP path.

### 3.3 Expert cache distribution and capacity

V2 arena currently:

- Trunk Q8: `1,244.14 MiB` wired
- Expert arena: `2,287.625 MiB` wired (includes `512` MTP HOBBIT slots = 272 MiB)
- State+KV: `359.4 MiB` wired, scratch `100.0 MiB` wired
- POSIX Tier-2: `637.5 MiB` experts + `95.5 MiB` KV + `51.0 MiB` top-16K embeddings

Routed wired budget = `2,015.6 MiB`. With HOBBIT 544 KiB slices, capacity is **~3,793 wired slots + 1,200 POSIX T2 slots = ~4,993 slots (34.8% of 14,336)**. If MXFP4 hot experts are retained, use a dual-size pool: e.g. `~900 × 816 KiB + ~2,300 × 544 KiB` wired, with the cache policy deciding the resident mix. `shifted4160` adds 128 MiB IOGPU (~225 more HOBBIT slots).

V2's cache problem was **not** raw capacity alone: it statically pinned 2,688 top-96 trace slots (only 66.6–75.4% mean holdout coverage) and left only 370 dynamic T1 slots, yielding ~80% real hit rate and 47–87 misses/step. V1's adaptive cache with only 2,208 wired slots achieved ~92% hit rate (~23.5 cold slices/token on a 256-token cold generation).

## 4. V3 runtime architecture

Build V3 from tested sections, not a new scheduler written from scratch:

1. **V1 adaptive expert cache/residency** (`Mistral5NanoExpertCache`, `NanoExpertResidency`, prompt-expert shielding) over the deduplicated V3 slice directory.
   - Remove V2 static top-96 pinning and epoch-pinning stalls.
   - Use full wired expert arena as runtime cache, POSIX T2 as victim cache.
   - Keep prompt-prefix shielding so the first decode tokens do not evict prompt-hot experts.
2. **V1 partial-latent TP4 semantics** with V2 fused `[3072/3840, M]` allreduce and V1-tested channel-sliced expert math.
3. **V2 measured kernels**: Q8_G32 linear GEMV/MMA (14.7 ms M=4, 16.2 ms M=6), HOBBIT/Bimodal MoE kernels (19.7–21.7 ms M=6), NEON CPU lm_head/top-8 assist, and V2 super-jumbo raw-L2 ring (107.7 µs M=1, 143 µs M=6).
4. **No per-layer synchronous NVMe stall**: V2's `resolveExactSlots` + `ioLock` path caused 26–46 ms slot resolve and 173–220 ms pump wait in K0 profiling. V3 must resolve/prefetch ahead on the dedicated worker using V1 lookahead/shielding and avoid blocking the ring pump.
5. **Quality gate before throughput sign-off**: V2 M3.3 failed ppl Δ1.21% vs ≤0.65% and greedy 96.58% vs ≥98%. Lock the MXFP4/HOBBIT mix against the 2,048-token holdout gate early; all-HOBBIT is only allowed if it passes.
6. **Batching**: implement/validate a true M=4 batched trunk/MoE step for 4 sessions; V1 continuous-four aggregate measurements did not scale like weight-reuse M=4 batching, so M4 must be measured, not assumed.

## 5. Phased implementation and gates

**Phase 0 — Packing + cache prototype (node1 then all 4):**

- Write V3 deduplicating packer; verify per-node 7.819 GiB (or 7.438 GiB all-HOBBIT), slice directory and parity vs current V1/V2 slices.
- Replay recorded trace and live canonical prompts through V1 adaptive policy with 4,993-slot HOBBIT/dual cache; gate: S1 hit **≥92%**, misses **≤30 slices/token**; zero swap.
- Run 4-node K0 prototype with existing V2 kernels + V3 cache; gate: warm S1 step **≤45 ms/token (≥22 tok/s)** and exact frozen output token parity.

**Phase 1 — V3 single-session engine:**

- Integrate V1 adaptive scheduler/cache with V2 kernels/ring; remove static pinning and synchronous miss stalls.
- Gate: warm S1 **≥22 tok/s** (target 22–25; stretch 25–27), cold S1 ≥15 tok/s, 4-rank exact parity, quality ppl ≤0.65%/greedy ≥98%, `swapouts_delta == 0`.

**Phase 2 — 4-session + MTP:**

- Implement and measure true M=4 batched step; measure both shared-route/fork and 4 independent-prompt routing.
- Gate: 4-session aggregate **≥60 tok/s** (target 70+); add MTP/tree verification only after K0 parity and quality pass.

## 6. Throughput estimates from measured components

### 1 session (K0, 0% lossless)

| Component | Estimate |
|---|---:|
| GPU: trunk Q8 ~14–16 ms + MoE M1 ~9–10 ms + attention ~1.5 ms | 25–28 ms |
| Ring: 72 barriers × 108 µs ideal / realistic | 8–14 ms |
| Exposed expert I/O at ≥92% hit (10–15 MB/token @ 1.57 GiB/s, partially overlapped) | 4–10 ms |
| Prep/readout/runtime overhead | 2–4 ms |
| **Total** | **39–56 ms/token → 18–26 tok/s** |

**Planning estimate: ~22 tok/s single-session central**; stretch **25–27 tok/s** only with ≥93% hit rate, hidden NVMe, and ~10 ms ring exposure. (V1 measured 12.14 tok/s cold; V2 currently 3–4 tok/s due cache/pipeline stalls.)

### 4 sessions (M=4 batched)

| Case | Step estimate | Aggregate |
|---|---:|---:|
| Shared-route / forked prompt | GPU ~36–42 ms + ring ~10–12 ms + I/O ~6–10 ms + overhead 3 ms ≈ 55–67 ms | **~60–73 tok/s** |
| Four divergent prompts | GPU ~36–42 ms + ring ~10–12 ms + I/O ~20–25 ms + overhead 3 ms ≈ 69–82 ms | **~49–58 tok/s** |
| 90+ tok/s stretch | Requires ≤45 ms/step, near-zero exposed NVMe, and either shared routing or MTP acceptance | **not a safe K0 promise** |

V3 planning target: **~22 tok/s single-session** (stretch 25–27) and **~60–70 tok/s 4-session aggregate** (stretch 90 only with MTP/shared-route mode). These estimates are anchored on the fresh 4-node measurements and V1's proven cache/runtime behavior, and must be validated by the Phase 0 hardware gate before committing to full implementation.
