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

## 2. E[A] (accepted tokens per step)

`E[A] = total_emitted_tokens / total_steps` over the eval run, where
`total_emitted_tokens` **includes the bonus token** (the target-sampled token that
follows the accepted prefix in the same step).

- Emission convention: **K drafts + 1 bonus = at most K+1 tokens per step**.
  (The K vs K+1 question is resolved HERE: bonus included in E[A], excluded from p.)
- Derived check: `tok/s = E[A] / step_time`. Example: Nano MTP v2 measured
  12.69 tok/s at 87.9 ms warm step → E[A] ≈ 1.115.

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

## 7. Baseline status

- **True Nano-engine baseline: NOT yet measured** (cluster deferred).
- Documented reference values (docs/redesign/2026-12-25-nano-phase1-mtp-v2-
  phase2-four-session-results.md): MTP v2 K=2 opt-in, 51.7–64.7% acceptance,
  12.69 tok/s sustained / 21.7–24.6 peak; K=0 default 12.14 cold / 13.75–14.19 warm.
- The previously circulated p=0.714 / E[A]=1.391 / 17.26 tok/s are **V3-engine**
  numbers — do not use (wiki §20-U1).
