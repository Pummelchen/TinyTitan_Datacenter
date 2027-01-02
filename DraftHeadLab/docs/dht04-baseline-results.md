# DHT-04 — True Nano-Engine MTP Baseline (measured 2027-01-02 on node1–node4)

First real cluster measurement of the production Nano engine's MTP v2 behavior.
Run with `bin/ttdd-test` (same code as production `bin/ttdd`; the latter untouched —
owned by the other AI agent). Bring-up mirrors `ttdd-watchdog.sh restart_all()`;
serve args mirror production (`--engine mistral --max-context 1048576`); env =
`run/cluster.env` (production 2-session profile: MAX_SESSIONS=2, KV_BITS=8,
KV_EXPAND_HOT=1, L2=128, QUALITY_LOSS_PCT=0) + per-K MTP overrides.

Protocol: canonical prompt `"difference swift vs c++ in detail in 10 chapters"`
(978 prompt tokens), `max_tokens=256`, greedy (temperature=0), cold request then
warm repeat, per K ∈ {0,1,2,3}. Counters from `NANO_CONTINUOUS4_EPOCH` log lines
(`MISTRAL_SERVE_TRACE_TIMING=1`), reset per request. Runner:
`eval/run_mtp_baseline.sh`; parser: `eval/summarize_mtp_baseline.py`;
raw reports: `reports/dht04/`.

## Results

| K | cold tok/s | warm tok/s | p (acc/prop) cold | p warm | E[A] cold | E[A] warm | NVMe reads cold/warm | swapOut | IOGPU |
|---|---|---|---|---|---|---|---|---|---|
| 0 (MTP off) | 10.84 | 10.91 | — | — | — | — | 7,215 / 7,304 | 0 | 3,988 MiB |
| **1** | **11.51** | **11.40** | **0.670** | **0.672** | 1.67 | 1.67 | 10,614 / 11,014 | 0 | 4,038 MiB |
| 2 | 11.19 | 10.34 | 0.622 | 0.547 | 1.97 | 1.85 | 12,291 / 12,925 | 0 | 4,038 MiB |
| 3 | 10.51 | 10.82 | 0.536 | 0.563 | 1.95 | 2.01 | 12,987 / 12,518 | 0 | 4,038 MiB |

Gates: **zero swapouts in all 8 requests**; max IOGPU 4,038 MiB < 4,300 MiB cliff.
K=3 ran cleanly — empirically confirming the DHT-23 design-note prediction that
buffer/slot sizing is K-independent (PD-12b).

## Key findings

1. **K=1 is the sweet spot under the production 2-session profile**: +6.2% cold,
   +4.5% warm vs K=0. MTP at K=1 *wins* — this contradicts the older "MTP regresses
   at 0% tier" note (that was measured at K=2 in a different configuration).
2. **K=2 and K=3 lose to K=1** despite higher E[A]: per-draft acceptance decays with
   depth (p: 0.67 → 0.62/0.55 → 0.54/0.56) and NVMe demand reads grow ~1.8× vs K=0,
   so draft+verify cost outpaces the acceptance gain. Deeper K needs a *better draft
   head*, not just more depth — this is the quantitative case for this project.
3. **True Nano baseline re-anchored**: p ≈ 0.67 (K=1), E[A] ≈ 1.67, best sustained
   11.51 tok/s cold under the production profile. The plan's old numbers
   (p=0.714, E[A]=1.391, 17.26 tok/s) were V3-engine misattributions (§20-U1/U2);
   the docs/redesign MTP-v2 numbers (51.7–64.7% acceptance, 12.69 tok/s sustained)
   were measured in yet another config (single-stream, different L1). All KPI
   targets must be re-derived from THIS table (same config as production).
4. **Training target quantified**: at K=1, raising p from 0.67 toward 0.85 lifts
   E[A] from 1.67 to 1.85 (+11% tokens/step); at K=2, raising per-draft p from
   ~0.59 avg toward 0.85 lifts E[A] from ~1.9 toward ~2.4 (+26%). Whether that
   converts to tok/s depends on step-time growth — measured next via the
   stepTime(K, acceptance) model fit (draftTime/verifyTime per K from these runs).

## Open details / follow-ups

- **Counter semantics nuance**: at K=1, decodeGen/steps = 256/112 = 2.29 tokens per
  verify step > the K+1=2 theoretical max — `steps`/`prop` counters don't map 1:1 to
  verify steps (shortlist `sl` vs full-head-fallback `fb` paths propose different
  counts; some decode steps run outside MTP). p = acc/prop is solid; the E[A]
  formula vs engine counters needs reconciliation with the engine's exact
  accounting before fitting stepTime constants. (DHT-04 follow-up.)
- **Stochastic (min_p) baseline not yet measured** — greedy only so far; pinned
  protocol requires both modes (docs/metrics.md). Follow-up run with sampling on.
- Warm ≈ cold here (10.91 vs 10.84 at K=0): the 978-token prompt + 256-token
  generation touches enough distinct experts that L1 doesn't stay warm between
  requests under the L1=2048 two-session clamp — consistent with the main-tracker
  OPT-01 finding (reclaiming +160..272 L1 slots should improve exactly this).
- Single-request D=1 only; D=2 aggregate baseline not yet measured.

## Incident note (for the owner)

`start-ttdd-test.sh` on node1 (and its repo source) has a latent bug: its
`SSH_OPTS` array is missing the leading `ssh` command, so `run_rank` for ranks 1–3
executes `-F` as a command ("command not found") and the emergency fallback
launcher **cannot start remote ranks as written**. The production watchdog
(`ttdd-watchdog.sh`) has the correct `SSH=(ssh ...)` array. Recommend fixing
`start-ttdd-test.sh` (repo + all nodes) — not done here (outside this task's
scope; the other AI owns main-line files).
