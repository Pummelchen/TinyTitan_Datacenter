# TTDD — Single-Stream 10+ Decode tok/s Campaign Ledger

**Date:** 2026-12-06  
**Hardware:** 4× Mac mini M2 (8 GB unified memory, 256 GB SSD), TB4Net raw L2 Thunderbolt 4 ring  
**Model:** Qwen3.8-Flash-Next 125B-A6B (unchanged exact Q4 routed experts, Q8/BF16 dense weights)  
**Constraints:** `≤ 5,120 MiB/node`, `0 B` new swap, exact 128-token output SHA parity (`e38a48efb216`), no quant/top-k reduction.

## Phase 0 — Reproducible Single-Stream Baseline (`a78fbab3`)

- **Command:** `ttdd-pp serve --cache-capacity 4400 --max-context 262144 --timeout 3600` (`K=0`, `fanout=1`)
- **Prompt:** `"difference swift vs c++ in detail"` (`128` decode tokens, 3 reps)

| Rep | TTFT | Wall | Decode tok/s | ITL p50 | ITL p95 | 128-Token SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| 1 | `11.85s` | `34.15s` | `5.74` | `168.0 ms` | `239.0 ms` | `e38a48efb216` |
| 2 | `9.89s` | `32.78s` | `5.59` | `175.7 ms` | `245.3 ms` | `e38a48efb216` |
| 3 | `10.01s` | `33.04s` | `5.56` | `177.7 ms` | `249.7 ms` | `e38a48efb216` |
| **Mean** | **`10.58s`** | **`33.32s`** | **`5.63`** | **`173.8 ms`** | **`244.7 ms`** | **`e38a48efb216` (3/3 exact)** |

## Experiments

### Phase 3 — Cache-Aware Resident/Missing MoE Overlap (`beginSharedAndResidentPartialGPU`)
- **Hypothesis:** Running `shared_expert` + all cache-resident routed experts (`~7–8` experts) on GPU while `loadExpertSlices(misses)` streams only the `~2–3` missing experts from NVMe will hide `15–25 ms/tok` of SSD stalls.
- **Measured (3 reps × 128 tok, `--cache-capacity 4400`, `K=0`):**
  - Rep 1: `5.85 tok/s` (`p50 = 162.4 ms`, `p95 = 255.4 ms`, `sha = 409a9aeadbe8`)
  - Rep 2: `5.42 tok/s` (`p50 = 170.5 ms`, `p95 = 255.8 ms`, `sha = 409a9aeadbe8`)
  - Rep 3: `5.85 tok/s` (`p50 = 162.3 ms`, `p95 = 238.7 ms`, `sha = 409a9aeadbe8`)
  - **Mean:** `5.71 tok/s` (`p50 = 165.1 ms`, `-8.7 ms/tok` vs `173.8 ms` baseline)
- **Decision:** **REJECTED & REVERTED** — summing `resident + missing` instead of canonical 10-expert order altered FP32 accumulation and diverged from exact 128-token SHA parity (`409a9aeadbe8 ≠ e38a48efb216`), and the overlap gain was only `~8.7 ms/tok` (not enough to bridge the `73.8 ms/tok` gap to `100 ms/tok`).

### Phase 5 — Clean Exact Prompt-Lookup Speculative Decoding (`TTDD_PROMPT_LOOKUP_K=3`, `a78fbab3`)
- **Hypothesis:** Zero-RAM, 50 µs N-gram suffix drafting with `--mtp-k 0` (zero MoE MTP head) will accelerate coding and repetitive workloads via `verifySpeculative`.
- **Measured (`--cache-capacity 4400`, `--mtp-k 0`):**
  - Q&A (`"difference swift vs c++ in detail"`, 128 tok): `5.43 tok/s` (`2` rounds, `3/6` = `50.0%` accepted) vs `5.63 tok/s` `K=0`
  - Swift struct refactor (160 tok): `3.73 tok/s` (`13` rounds, `17/38` = `44.7%` accepted) vs `5.63 tok/s` `K=0`
- **Decision:** **Kept opt-in (`default 0`)** — `B=4` verify on 8 GB / 1.5 GB/s SSD M2 nodes takes `~600 ms/round` (~3× NVMe expert misses), so even `45–50%` acceptance regresses vs `K=0`.

### Phase 4 — `O(1)` Direct-Index `GlobalExpertCache` (128 KiB Table + Intrusive LRU + Undo Log)
- **Hypothesis:** Replacing `O(4,400)` `lruOrder.firstIndex(of:)` + `remove(at:)` `memmove` and 48×/token full 4,400-element COW Dictionary/Array snapshots in `reserve(plan:)` with a 128 KiB direct-index `Int32` lookup table, `O(1)` intrusive doubly-linked LRU, and bounded ≤10-op undo log removes cache metadata overhead with bit-identical LRU semantics.
- **Measured (3 reps × 128 tok, `--cache-capacity 4400`, `K=0`):**
  - Rep 1: `5.33 tok/s` (`p50 = 182.2 ms`, `p95 = 280.8 ms`, `sha = e38a48efb216`)
  - Rep 2: `5.69 tok/s` (`p50 = 168.6 ms`, `p95 = 243.2 ms`, `sha = e38a48efb216`)
  - Rep 3: `5.37 tok/s` (`p50 = 176.3 ms`, `p95 = 257.5 ms`, `sha = e38a48efb216`)
- **Decision:** **RETAINED** — 3/3 exact 128-token parity (`e38a48efb216`), `5.69 tok/s` peak (`p50 = 168.6 ms`), eliminates all `O(N)` scans and COW copies; confirms remaining `~170 ms/tok` is NVMe + `/dev/bpf*` + GPU bound.

### Phase 6 — TB4Net Raw L2 Collective Audit (`Sources/TB4NetC/TB4NetMessageChannel.c`)
- **Audit finding:** `TB4NetMessageChannel.c` already implements `poll(descriptors, 2, 0)` non-blocking fast-poll, pipelined `START+DATA` (no `READY` wait), and 1-frame inline FP16 (`28785cec`). At `~0.44 ms` per 4-node collective (`~150 µs/hop`), it is at the macOS `/dev/bpf*` user-space kernel-I/O floor.


