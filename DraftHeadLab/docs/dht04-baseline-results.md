# DHT-04 — True Nano-Engine MTP Baseline (measured 2027-01-02 on `node1`–`node4`)

Complete cluster baseline measurement of the production Nano engine's MTP v2 behavior across:
1. **Greedy (`temperature=0`, `D = 1`)** across `K ∈ {0, 1, 2, 3}` × `cold / warm`
2. **Stochastic `min_p` (`temperature=0.7, min_p=0.05, seed=42`, `D = 1`, `BUG-05`)** across `K ∈ {0, 1, 2}` × `cold / warm`
3. **Two-session `D = 2` concurrent aggregate (`SESSIONS=2`, greedy, `BUG-06`)** across `K ∈ {0, 1}` × `cold / warm` (Swift/C++ + Rust/Go canonical prompts)

Run with `bin/ttdd-test` (`bin/ttdd` untouched); bring-up mirrors `ttdd-watchdog.sh restart_all()`; env = `run/cluster.env` (`MAX_SESSIONS=2`, `KV_BITS=8`, `KV_EXPAND_HOT=1`, `L2=128`, `QUALITY_LOSS_PCT=0`). Runner: `eval/run_mtp_baseline.sh`; reconciled parser: `eval/summarize_mtp_baseline.py` (`BUG-07`); raw reports: `reports/dht04/`.

## 1. Greedy `D = 1` Baseline (`temperature = 0`, 978-tok prompt, `max_tokens = 256`)

| K | cold tok/s | warm tok/s | `p` cold / warm | `E[A]_verify` cold / warm | `E[A]_overall` cold / warm | verify / bypass steps (cold) | NVMe cold / warm | swapOut | IOGPU |
|---|---:|---:|---|---|---|---|---|---:|---:|
| `0` (MTP off) | 10.84 | 10.91 | — | — | 1.00 / 1.00 | `0 / 255` | 7,215 / 7,304 | 0 | 3,988 MiB |
| **`1`** | **11.51** | **11.40** | **0.670 / 0.672** | **1.67 / 1.67** | **1.41 / 1.44** | `112 / 68` | 10,614 / 11,014 | 0 | 4,038 MiB |
| `2` | 11.19 | 10.34 | 0.622 / 0.547 | 1.97 / 1.85 | 1.61 / 1.51 | `100 / 58` | 12,291 / 12,925 | 0 | 4,038 MiB |
| `3` | 10.51 | 10.82 | 0.536 / 0.563 | 1.95 / 2.01 | 1.61 / 1.62 | `102 / 56` | 12,987 / 12,518 | 0 | 4,038 MiB |

## 2. Stochastic `min_p` `D = 1` Baseline (`temperature = 0.7, min_p = 0.05, seed = 42`, `BUG-05`)

| K | cold tok/s | warm tok/s | `p` cold / warm | `E[A]_verify` cold / warm | `E[A]_overall` cold / warm | verify / bypass steps (cold / warm) | NVMe cold / warm | swapOut | IOGPU |
|---|---:|---:|---|---|---|---|---|---:|---:|
| **`0` (MTP off)** | **11.69** | **11.76** | — | — | 1.00 / 1.00 | `0/255` · `0/255` | 7,346 / 7,433 | 0 | 3,988 MiB |
| `1` | 11.02 | 11.31 | **0.590 / 0.693** | 1.59 / 1.69 | 1.37 / 1.45 | `117/69` · `114/62` | 10,564 / 10,921 | 0 | 4,038 MiB |
| `2` | 10.85 | 10.98 | 0.575 / 0.606 | 1.86 / 1.90 | 1.52 / 1.67 | `102/65` · `115/37` | 12,142 / 12,648 | 0 | 4,038 MiB |

## 3. Concurrent Two-Session `D = 2` Aggregate Baseline (`SESSIONS = 2`, 2×256 = 512 tok, `BUG-06`)

| Config | cold agg tok/s | warm agg tok/s | step_ms cold / warm | MTP verify steps | NVMe cold / warm | swapOut | IOGPU |
|---|---:|---:|---|---:|---|---:|---:|
| **`D2_K0` (MTP off)** | **12.74** | **13.39** | 78.5 / 74.7 ms | 0 | 15,901 / 13,528 | 0 | 3,988 MiB |
| `D2_K1` (`MTP=1, K=1`) | 12.31 | 13.34 | 81.2 / 75.0 ms | 0 (solo-only gate) | 17,226 / 14,171 | 0 | 4,038 MiB |

*(Note on `D = 2`: `Mistral5NanoServeCommand.swift:1632` intentionally engages `soloMTPBudget > 0` only when `decodingIDs.count == 1 && decodingIDs[0] == 0`; during `D >= 2` batched decode, `stepMultiSessionDecode` runs `K = 0` `batch2_fast` across both sessions, while enabling `TTDD_NANO_MTP=1` still reserves the MTP L1 carve-out [+50 MiB IOGPU, slightly more cold NVMe reads].)*

## 4. Exact Counter Reconciliation (`BUG-07` — CLOSED)

Why `decodeGen / mtpVerifySteps = 256 / 112 = 2.29 > K + 1 = 2.0` at `K = 1`:
- `mtpVerifySteps` (`steps`) increments **only** inside `verifyCausalTokens` (`V = 1 + drafts.count >= 2`).
- Whenever `NanoAdaptiveMTPGate` recommends `K = 0` (the 2 mandatory cold warmup steps or `< 88%` L1 hit rate) **or** `c1.top1Margin < c1MinMargin` (`1.25` default at `0%`), `stepSpeculativeMTP` executes the fast 1-token `advanceSingleToken` bypass (`1` token emitted, `0` verify steps, `0` proposed drafts, while `sl + fb` still increments for `c1`'s margin evaluation!).
- Plus `1` initial post-prefill TTFT token (`sampleSlotInitialToken`).
- Exact identity across every run:
  - `total_model_passes = decodeGen - acc = 1 (TTFT) + steps + bypass_steps`
  - At `K = 1` cold (`gen = 256, steps = 112, acc = 75`): `bypass_steps = (256 - 1) - (112 + 75) = 68`, `total_model_passes = 256 - 75 = 181` (`1 + 112 + 68 = 181`), **`E[A]_verify = 1 + 75/112 = 1.670 <= 2.0`**, and **`E[A]_overall = 256 / 181 = 1.414 <= 2.0`**.
