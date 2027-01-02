# DraftHeadLab — Nano Draft-Head Training

Standalone side project: train a better speculative draft head for Mistral 5 Nano on the
TTDD production Nano engine (`NanoDistributedBackend` MTP v2 path), targeting higher draft
acceptance and a measured paired-A/B tok/s win. Lossless only — no quality loss, ever.

**Single source of truth:** the GitHub wiki page `Draft-Head-Training.md`
(TinyTitan_Datacenter wiki) — charter, decisions (PD-01..13), task list (DHT-01..26),
risk register, audit logs (§16–§28), progress log. This folder is the *code and data home*
(PD-09, decided 2027-01-02 by owner instruction); the wiki remains the plan of record.
Read the wiki §6/§15 and the latest audit log before working in here.

## Status

Scaffold created 2027-01-02. Execution starts with Phase 0 (wiki §9): DHT-03 provenance
register → DHT-01/02 → DHT-04 eval harness + true Nano baseline → DHT-23 design note
(goes in `docs/design/`).

## Structure

```
DraftHeadLab/
├── docs/               Design notes & metric definitions (DHT-23, DHT-04 outputs)
│   └── design/         Interface/init/supervision/K design note (DHT-23)
├── pipeline/           Executable pipeline stages
│   ├── harvest/        Trace capture + shard writer — DHT-05/06 (only if interface (b))
│   ├── train/          Head training loop (MLX) — DHT-02/07
│   ├── repack/         Re-pack tool → TTDD draft format — DHT-08 (staging-dir ONLY)
│   └── orchestrate/    Nightly orchestrator — DHT-09 (window, watchdog, reports)
├── eval/               Eval harness — DHT-04; sets/ holds DHT-14 eval sets + exclusion list
├── data/               Corpora & governance — DHT-10..13, DHT-21 (large files gitignored)
├── tools/              DHT-25 secrets scanner, DHT-26 artifact validator, backup scripts
├── reports/            Local run logs (gitignored); morning reports live in wiki §15
├── ENV.example         Environment template — copy to .env (gitignored), never commit secrets
└── .gitignore          Data, checkpoints, traces, secrets, logs
```

## Hard rules (from wiki §4/§8/§13 — summary, wiki wins on conflict)

- TTDD binaries run on nodes only; builds on node1; TB4NetC always `-O2`.
- Never touch `bin/ttdd-test`, `Vendor/TB4Net/`, `legacy/pre-redesign/`, root `README.md`.
- Re-pack writes to a staging directory only — never into live model dirs (DHT-08/§19-D).
- Promotion of a head only on explicit owner instruction, with tested rollback (DHT-18).
- No cluster load of a candidate artifact before DHT-26 validation passes.
- Data egress to the DeepSeek API: public/synthetic content only — never FXAI code,
  production logs, or credentials (wiki §7 D6, §22-B).
- Every corpus shard passes the DHT-14 hash-exclusion list and DHT-25 secrets/PII
  scanner before tokenization.
- Hard invariants on any cluster run: exact greedy parity, `ppl_delta_pct = 0`,
  `swapouts_delta = 0` on all 4 nodes.
