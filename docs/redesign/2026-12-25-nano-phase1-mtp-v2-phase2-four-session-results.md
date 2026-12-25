# Mistral 5 Nano — Phase 1A (`K = 0`), Phase 1B (`MTP v2`), Phase 2 (`4-Session Continuous Batching`) & Universal Three-Role Agent Prompt Qualification

> **Date:** 2026-12-25
> **Cluster:** 4 × Apple Mac mini M2 (8 GB unified LPDDR5, raw-L2 TB4 ring `0x88B5`, macOS 27.3.1 / Xcode 27.3 / Swift 6.4.4)
> **Status:** Complete, physically qualified across `node1`–`node4` (`0` text `Swapouts` on all 4 nodes, `100%` bit-for-bit greedy & disconnect survivor parity), and deployed to live production (`http://100.121.201.101:8089/v1`; emergency fallback `bin/ttdd-test` and `mistral-run/ttdd-test` untouched).

---

## 1. Executive Summary

All three stages of the Mistral 5 Nano master roadmap ([Phase 1A](2026-12-23-nano-phase1-single-session-plan.md) → [Phase 1B MTP v2](2026-12-23-nano-drafting-engine-mtp-v2-plan.md) → [Phase 2 4-Session Continuous Batching](2026-12-23-nano-phase2-four-session-plan.md)) and the universal **Three-Role Agent Architecture** system prompt (`TTDDSystemPrompt.defaultPrompt`) have been implemented, unit-tested, and physically qualified across all four nodes:

1. **Universal Three-Role Agent Architecture System Prompt & `2,048`-Token Cross-Slot Pinning (`Sources/CLI/TTDDSystemPrompt.swift`, `NanoDistributedBackend.pinnedSystemPrefixMilestone = 2_048`):**
   - Prepends the mandatory 9-section Three-Role Agent Architecture (`ROLE 1: LEAD ENGINEER / ORCHESTRATOR`, `ROLE 2: AGENT SUPERVISOR / WATCHDOG`, `ROLE 3: SPECIALIST WORKERS`) across every HTTP and CLI endpoint (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `run-mistral`).
   - Pins an immortal self-contained snapshot at **`2,048` tokens** (`NanoSparseKVStore.allVisibleLimit`), reducing TTFT on brand-new user prompts from **`44.50 s` cold** (`2,113` tokens at **`47.49 tok/s`** block-major super-prefill) down to **`3.31–3.68 s`** (`cached = 2,048` across any of the 4 session slots) and **`320.5–384.1 ms`** on sticky-slot conversational repeats (`prefillNew = 1` token).
2. **Phase 1A — Single-Session `K = 0` Optimizations (`Milestones S0–S4`):**
   - `MachVMStatsSnapshot` (`Swapins` + `Swapouts` telemetry), 4-rank `[NANO-PROF]` attribution, async Rank-0 SSE producer/consumer (`MistralAsyncSSEEmitter`), CPU NEON/Accelerate `NanoAMXSpeculativeRouter` (`affinityTag: 4`, dedicated to `L+2` & cross-block prefill/verify/multi-slot lookahead while `specCommandQueue` handles `42 µs` `L+1` GPU routing), non-LRU-polluting prefill L1 admission (`reservePrefillTailIDs`) + LBA-sorted `2,048`-token block-major super-prefill (`47.01–47.49 tok/s`), and overlapped hot-GPU + parallel cold-`F_NOCACHE` `>16K` DCP decode (**`10.12 tok/s`** at `15,118` tokens — **`2.02×` faster** than the Dec 20 `5.00 tok/s` baseline; **`11.20–11.39 tok/s`** at `2,113..2,369` DCP tokens).
   - Short-context (`≤2K`) single-stream `K = 0` reaches **`13.75–14.19 tok/s`** sustained (`70.5–72.7 ms/tok`, **`min ITL = 65.9 ms = 15.17 tok/s`** peak on L1 hits, **`85.6 ms` / `303.7 tok/s`** cached prefill) with **`0` `Swapouts`** across `node1`–`node4`.
3. **Phase 1B — Clean-Sheet TTDD Drafting Engine (`MTP v2`, `Milestones D0–D3`, `Sources/Mistral5Nano/NanoMTPDraftEngine.swift`):**
   - Fixes all six failure causes of legacy MTP directly inside `NanoDistributedBackend`: TP4 column-sharded `mtp_linear` (`9.44 MiB/rank`), `expertSlab`-mounted `mtp_experts.bin` (`virtual layer 255`), in-place `16,384`-token (`24.5 MiB/rank`) shortlist draft `lm_head` (`0 MiB` extra `IOGPU`), single-pass `V = 2..4` `nano_gemm_bf16_batch4_fast` + `mxfp4VerifyW2DirectLUTPSO` causal verification with zero-replay GDP/KV checkpoint rollback (`0` target replay on partial rejection), and single-hop lossless multi-position `min_p` rejection sampling (`100%` greedy & stochastic token-exact parity).
   - Fixing `guard tokenCount >= 1` in `NanoAMXSpeculativeRouter`, sparse-block verify lookahead, and non-shield-eroding speculative `lruHead` admission (`reserveSpeculativeVerifyIDs` + `promoteAcceptedDraftExperts`) raised `MTP v2` `PFhit` from `46` → **`28,519`** and cut NVMe demand reads by **`-54.6%`** (`44,200 → 20,048`).
   - Reaches **`21.7–24.6 tok/s` peak (`min ITL = 40.61–46.13 ms/tok`)** on L1-hit streaks (`51.7–64.7%` draft acceptance) and **`12.69 tok/s`** sustained 128-token average (`0` `Swapouts`). Because unaccepted cold-expert NVMe waits on 8 GB nodes (`L1 = 2,352 / 14,336` total experts = `16.4%`) keep sustained average slightly below `K = 0` (`13.75 tok/s`), `TTDD_NANO_MTP=1` remains opt-in per the Milestone `D3` gate while all `batch2..4` trunk, grouped MXFP4, and multi-slot sampling kernels directly power Phase 2.
4. **Phase 2 — Zero-Swap 4-Session Continuous Batching (`Milestones M1–M5`, `Sources/Mistral5Nano/NanoMultiSessionEngine.swift`, `MistralContinuousFourScheduler`):**
   - Promoted to the default `--engine mistral` serving mode (`ServeOptions.mistralServingPath = .continuousFour`; `--mistral-serving single-stream` remains available as an explicit single-slot override) so parallel Three-Role agent sessions (`Lead Engineer` + `Watchdog` + `Specialist Workers`) execute concurrently without head-of-line blocking.
   - `NanoSessionSlot[0..3]` shares `NanoTrunkSlab` (`2,198.0 MiB`) + `expertSlab` (`L1 = 2,288 = 1,848.8 MiB`, `L2 = 128 = 102.0 MiB`) at **`IOGPU = 4,242.6 MiB < 4,300 MiB`** (`0` post-init `MTLBuffer` allocations, `0` text `Swapouts` across all 4 nodes).
   - Includes prefix-affinity sticky slot selection (`selectBestFreeSlot`), `2,048`-token block-major slot super-prefill when `0` decode slots are active (`47.49 tok/s`) + non-polluting `B = 64` interleaved prefill during active decode, Wave-1/Wave-2 resident-vs-pending MXFP4 GPU+NVMe overlap, batched single-CB multi-lane DCP indexer scoring, single-hop `D`-slot `min_p`/argmax sampling with per-slot `cancelMask`, and native **Pixtral multimodal vision** (`images`, `PDF`, `video`) support.

---

## 2. Controlled 4-Node Physical Qualification Tables (`node1`–`node4`)

### 2.1 Phase 1A (`K = 0`) vs Phase 1B (`MTP v2`) Single-Session Summary

| Mode & Context Regime | TTFT / Prefill | Sustained Decode `tok/s` | Peak (`min ITL`) | `IOGPU` (`MiB`) | 4-Node `Swapouts` | Exactness Gate |
| --- | --- | ---: | ---: | ---: | :---: | --- |
| **`K = 0` Short-Context (`≤2K` all-visible)** | `85.6 ms` (`303.7 tok/s`) warm; `2.42 s` cold (`75` tok) | **`13.75–14.19 tok/s`** | **`15.17 tok/s`** (`65.9 ms`) | `4,267.2` | `0` | `19/19` unit + 4-rank exact |
| **`MTP v2` (`K = 2`, `TTDD_NANO_MTP=1`, opt-in)** | `87.9 ms` warm | **`12.69 tok/s`** (`51.7–64.7%` accept) | **`21.7–24.6 tok/s`** (`40.6–46.1 ms`) | `4,267.2` | `0` | `100%` greedy & stochastic `min_p` parity |
| **`K = 0` Three-Role System Prompt (`2,113` tok, `>2K` DCP)** | **`44.50 s` (`47.49 tok/s`)** cold; **`3.31 s`** cross-prompt (`2,048` hit); **`320.5 ms`** sticky-slot (`2,112` hit) | **`11.20–11.39 tok/s`** | `11.80 tok/s` (`84.7 ms`) | `4,242.6–4,268.1` | `0` | `100%` greedy parity |
| **`K = 0` Long-Context (`15,118` tok, hot+cold `>16K` DCP)** | `47.01 tok/s` super-prefill | **`10.12 tok/s`** (`2.02×` vs `5.00` Dec 20) | `10.45 tok/s` | `4,267.2` | `0` | Exact hot+cold LSE parity |

### 2.2 Phase 2 (`continuous-four`, Default `--engine mistral`) `D = 1, 2, 4` Scaling Matrix

#### A. Short-Context (`≤2K` All-Visible, `192` Generated Tokens/Session, `L1 = 2,288 / L2 = 128`)

| Active Sessions (`D`) | Aggregate Decode `tok/s` | Per-Session `tok/s` | Median ITL (`ms`) | p95 ITL (`ms`) | `IOGPU` (`MiB`) | 4-Node `Swapouts` | Greedy Token Parity vs Solo `D = 1` |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`D = 1`** (post-4-prompt L1 mix) | **`11.98 tok/s`** | **`11.98 tok/s`** | `84.0 ms` | `102.3 ms` | `4,242.6` | `0` | Reference (`100%`) |
| **`D = 2`** (`384` tokens) | **`13.25 tok/s`** | **`6.74 tok/s`** | `149.6 ms` | `177.7 ms` | `4,242.6` | `0` | **`100%` exact (`True`)** |
| **`D = 4`** (`768` tokens) | **`14.65 tok/s`** (`1.88×` vs legacy `parallel-eight` `7.8 tok/s`) | **`3.79 tok/s`** | `272.0 ms` | `315.3 ms` | `4,242.6` | `0` (vs legacy `1.1 GB` swap) | **`100%` exact (`True`)** |

#### B. Production Three-Role Agent Prompt (`>2K` DCP Sparse Attention, `2,113..2,124` Prompt Tokens + `256` Generated Tokens/Session across 4 Unrelated Technical Domains)

| Active Sessions (`D`) | Aggregate Decode `tok/s` | Per-Session `tok/s` | Median ITL (`ms`) | p95 ITL (`ms`) | `IOGPU` (`MiB`) | 4-Node `Swapouts` | Greedy Token Parity vs Solo `D = 1` |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **`D = 1`** (`Slot 0` / `L1=2,320`) | **`11.18–11.39 tok/s`** | **`11.18–11.39 tok/s`** | `87.3–89.0 ms` | `100.6 ms` | `4,242.6–4,268.1` | `0` | Reference (`100%`) |
| **`D = 2`** (`512` tokens) | **`11.82–11.90 tok/s`** | **`5.98–6.02 tok/s`** | `165.9–169.4 ms` | `202.9–205.8 ms` | `4,242.6` | `0` | **`100%` exact (`True`)** |
| **`D = 4`** (`1,024` tokens, `prefillNew = 4`) | **`13.23–13.33 tok/s`** (`14.65–15.21 tok/s` steady step rate at `263–273 ms` medITL) | **`3.39–3.70 tok/s`** | `263.0–301.1 ms` | `337.6–344.1 ms` | `4,242.6` | `0` | **`100%` exact (`True`)** |

> **Why `D = 4` across 4 unrelated domains stabilizes at `13.23–15.21 tok/s` on 8 GB M2 nodes:**
> Under 4 unrelated technical prompts (`Swift/C++`, `C11/ARM64 lock-free`, `Swift NVMe storage`, `Sparse MoE routing`), each MoE block activates `E_unique(4) ≈ 33–36` unique `816 KiB` expert slices (`3.4×` single-session expert demand) against an `L1 = 2,288` (`16.0%` of `14,336` experts) 8 GB wired budget. Telemetry confirms `~5.5` synchronous cold NVMe demand reads per MoE block (`39,319` reads across `256` `D = 4` steps = `153.6` slices = `125.3 MiB/step/node` from ANS2 NVMe), placing `D = 4` directly on the physical 8 GB Mac mini M2 loaded ANS2 random-read ceiling while amortizing `100%` of the `2.20 GiB` BF16 trunk + `393 MiB` `lm_head` across all 4 sessions with **`0` swapouts**.

### 2.3 Resilience & Multimodal Gates on `continuous-four`

- **Exit Gate `M4` (Mid-Stream Client Disconnect + Immediate Freed-Slot Reuse):**
  - `4` concurrent `128`-token streaming requests (`P0..P3`); client `#2` closed its TCP socket mid-stream after `24` chunks while request `#5` (`P4`, `64` tokens) immediately acquired freed `Slot 2` (`cached = 2,048`).
  - Result: **`survivor_exact_parity = True`** (`P0, P1, P3` matched solo `D = 1` character-for-character; `P4` completed all `64` tokens cleanly; `0` TB4 ring errors).
- **Pixtral Multimodal Vision on `continuous-four`:**
  - Verified `POST /v1/chat/completions` with `image_url` (`data:image/png;base64,...`) directly through `MistralContinuousFourScheduler` → **`HTTP 200`, `32` completion tokens**.
- **Unit & Integration Suites (`node1`, Swift 6.4.4 `-strict-concurrency=complete -warnings-as-errors`):**
  - `NanoDistributedBackendTests`: **`19/19` passed** (including `testRealPackageFourSessionContinuousBatchMatchesSoloDecodeBitForBit` and `testRealPackageNanoMTPDraftEngineAndZeroReplayVerifyParity`).
  - `OpenAIURLServiceParityTests`: **`8/8` passed** (including `testUniversalTTDDSystemPromptAppliedAcrossAllModelsAndEndpoints`).
  - `CoreTests`, `TransportTests`, `ServeCommandTests`: **all passed (`0` failures)**; `swiftlint lint --strict` **`0` violations** across all 24 modified/new source and test files.
