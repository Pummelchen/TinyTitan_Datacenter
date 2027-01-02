# DHT-04 — Pinned Metric Definitions

Date: 2027-01-02 · Status: definitions written; harness skeleton in `eval/`;
**true Nano baseline measurement DEFERRED — requires the 4-node cluster**
(nodes busy with the other AI agent per owner instruction 2027-01-02).

These definitions pin every metric used in wiki §3/§11 so measurements are
comparable across nights and agents. Any change requires a wiki §6 decision entry.

## 1. Acceptance p (per-token)

`p = accepted_draft_tokens / proposed_draft_tokens`, counted over draft proposals
that reached verification (warmup steps excluded). A draft token is "accepted" if
the target model's verification emits it as part of the accepted prefix.

- Measured per eval run on the fixed real eval set, **K pinned** via
  `TTDD_NANO_MTP_K`, cache state (warm/cold) recorded per run.
- Reported separately for **greedy** and **stochastic min_p** sampling modes.

## 2. E[A] (accepted tokens per step — reconciled with engine counters, BUG-07)

Two exact `E[A]` views are reported by `eval/summarize_mtp_baseline.py` from `NANO_CONTINUOUS4_EPOCH`:

1. **`E[A]_verify = 1 + acc / steps`** (`steps = mtpVerifySteps`): tokens emitted per multi-token `verifyCausalTokens` pass (`1` verified bonus token + `acc / steps` accepted drafts). Strictly bounded in `[1.0, K + 1]`.
2. **`E[A]_overall = decodeGen / (decodeGen - acc)`**: effective tokens emitted per total model forward pass across `1` initial TTFT sample + `steps` verify passes + `bypass_steps` (`bypass_steps = (decodeGen - 1) - (steps + acc)` single-token `advanceSingleToken` passes when `NanoAdaptiveMTPGate` recommends `K = 0` or `c1.top1Margin < c1MinMargin`). Strictly bounded in `[1.0, K + 1]`, satisfying `tok/s = E[A]_overall / step_time_overall`.

- Emission convention: **K drafts + 1 bonus = at most K+1 tokens per verify step** (bonus included in `E[A]`, excluded from `p`).

## 3. Step time

`step_time = wall time per decode step` at the pinned K, reported as
`stepTime(K, acceptance)` — never assume constant step time across K
(verify cost grows with K; wiki §17-N).

## 4. Offline proxy (relative-only)

`proxy_agreement = draft_top1_matches / total_positions`, comparing the draft
head's top-1 prediction against **pre-captured target-model argmax** at each
position of the retained eval captures.

- Captures are produced during cluster baseline/harvest sessions (a single node
  cannot run the 95B TP4 target — wiki §21-E).
- **Relative-only**: teacher-forced prefixes overestimate autoregressive
  acceptance (exposure bias, wiki §17-M). Cluster evals remain ground truth.
- Tool: `eval/proxy_compare.py` (skeleton in this repo).

## 5. Eval set policy (anti-Goodhart, wiki §19-E)

- Three disjoint splits: **train / validation / test**.
- Model selection (nightly "adopt if better") uses **validation** only.
- Final M3/M4 numbers are reported on the **test** split, never used for selection.
- Eval sets are REAL prompts only, never synthetic; protected by the persistent
  hash-exclusion list (DHT-14) with canary testing.
- Harness code version-frozen during a measurement campaign; results append-only.

## 6. Cluster eval protocol

1. Re-pack candidate to staging dir (DHT-08) → DHT-26 validation → single-rank
   smoke → 4-rank boot.
2. Pin `TTDD_NANO_MTP_K`; record K, cache state, bundle SHA-256, date.
3. Run fixed real eval set, greedy AND stochastic min_p modes.
4. Record: p, E[A], stepTime(K), tok/s, swapouts_delta (must be 0), parity gates.
5. Append results to wiki §15 — never overwrite previous entries.

## 7. Baseline status (MEASURED 2027-01-02 — see `docs/dht04-baseline-results.md`)

- **Greedy `D = 1` (`K = 0..3`, production `cluster.env`):** `K = 0` `10.84 / 10.91 tok/s`; **`K = 1` `11.51 / 11.40 tok/s` (`p = 0.670 / 0.672`, `E[A]_verify = 1.67`, `E[A]_overall = 1.41 / 1.44`)**; `K = 2` `11.19 / 10.34 tok/s` (`p = 0.622 / 0.547`); `K = 3` `10.51 / 10.82 tok/s` (`p = 0.536 / 0.563`).
- **Stochastic `min_p` `D = 1` (`temp = 0.7, min_p = 0.05`, `K = 0..2`):** `K = 0` `11.69 / 11.76 tok/s`; `K = 1` `11.02 / 11.31 tok/s` (`p = 0.590 / 0.693`, `E[A]_verify = 1.59 / 1.69`); `K = 2` `10.85 / 10.98 tok/s` (`p = 0.575 / 0.606`).
- **Concurrent `D = 2` aggregate (`SESSIONS = 2`, greedy):** `K = 0` `12.74 / 13.39 tok/s`; `K = 1` `12.31 / 13.34 tok/s` (MTP solo-gated at `D >= 2`).
- Zero swapouts (`swapOut = 0`) across all 18 cluster requests; max IOGPU `4,038 MiB < 4,300 MiB`.
