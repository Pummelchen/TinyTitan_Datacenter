# Frozen Held-Out Real Eval Sets (DHT-14 / BUG-08)

- **Frozen date:** 2027-01-02
- **Policy (wiki §7, §19-E, `docs/metrics.md` §5):**
  - Disjoint **validation** (`val_*.txt` — nightly/weekly model selection) and **test** (`test_*.txt` — final M3/M4 milestone reporting, never used for checkpoint selection) splits.
  - **100% real domain prompts** authored directly for TTDD systems/Swift/C99/Metal/NEON and FXAI finance/quant/accounting/legal-risk evaluation (never DeepSeek/self-play synthetic corpora), anchored by the canonical benchmark prompts (`difference swift vs c++ in detail in 10 chapters` in validation; `difference rust vs go in detail in 10 chapters` in test).
  - Protected by `eval/exclusion_list.json` (`python3 eval/exclusion_list.py build --eval-sets eval/sets/*.txt --out eval/exclusion_list.json`), verified via `canary` self-test and applied (`--drop`) across all `data/shards/*.jsonl` and `prompts/*.jsonl` files.

| Split | File | Domain | Prompts | Role |
|---|---|---|---:|---|
| Validation | `val_systems_swift_c_metal.txt` | Systems / Swift 6 / C99 / NEON / Metal / MoE | 8 | Model selection & weekly proxy/cluster validation |
| Validation | `val_finance_quant_risk.txt` | Finance / Quant / Accounting / Time-Series / Risk | 8 | Model selection & weekly proxy/cluster validation |
| Test | `test_systems_swift_c_metal.txt` | Systems / Swift 6 / C99 / Metal / Distributed Ring | 8 | Frozen final M3/M4 milestone test split |
| Test | `test_finance_quant_risk.txt` | Forensic Accounting / Walk-Forward Quant / Credit Risk | 8 | Frozen final M3/M4 milestone test split |
