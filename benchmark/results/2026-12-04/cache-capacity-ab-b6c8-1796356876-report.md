# Cache-capacity paired A/B on the hardened binary (K=0)

**Verdict: B (3200 slots) LOSES. Do not adopt 3200 slots.** All three interleaved B-A deltas are negative beyond the historical and fresh repeat spans; 2240 slots remains the production capacity.

Configuration: attested `b6c8f12b4ef5…` binary (receipt commit `404faa53`) on node1-node4, verified by hash + receipt in every run's preflight; 256-token prompt; 64 generated tokens; warmup 16; 47 measured steps; A=2240 and B=3200 slots in A,B,A,B,A,B,A order; whole-run watchdog 1240 s; TB4Net transport.

| Run | Arm | Slots | Slowest-rank tok/s | Max wall ms/step | Mean experts.load s | Max footprint bytes | 47/47 | Zero swap/pages |
|---:|:---:|---:|---:|---:|---:|---:|:---:|:---:|
| 1 | A | 2240 | 2.334176 | 428.417 | 15.451296 | 4257418816 | yes | yes |
| 2 | B | 3200 | 2.291736 | 436.350 | 12.554256 | 5070049408 | yes | yes |
| 3 | A | 2240 | 2.457869 | 406.856 | 14.738656 | 4258385472 | yes | yes |
| 4 | B | 3200 | 2.229180 | 448.596 | 12.473112 | 5072556160 | yes | yes |
| 5 | A | 2240 | 2.349995 | 425.533 | 14.859324 | 4255075880 | yes | yes |
| 6 | B | 3200 | 2.149682 | 465.185 | 12.602638 | 5069312152 | yes | yes |
| 7 | A | 2240 | 2.423722 | 412.589 | 14.740273 | 4259270208 | yes | yes |

| Pair | B-A tok/s | B-A % | B-A experts.load s |
|---|---:|---:|---:|
| 1->2 | -0.042440 | -1.818% | -2.897039 |
| 3->4 | -0.228690 | -9.304% | -2.265544 |
| 5->6 | -0.200313 | -8.524% | -2.256685 |

Mean paired delta: **-0.157148 tok/s**. Fresh decision span: **0.142054 tok/s** (A span 0.123693, B span 0.142054).

## Interpretation

B raises the expert cache from 2,240 to 3,200 slots (+802,160,640 bytes / 765 MiB per node before footprint variation). It does reduce `experts.load` in every pair by about 2.3-2.9 s, but that saving does not translate into decode throughput: every paired B-A decode delta is negative (-1.82%, -9.30%, -8.52%). The larger cache therefore adds memory pressure and does not buy speed in this configuration. Keep the 2,240-slot capacity; do not credit the `experts.load` reduction as a performance win.

## Correctness and raw evidence

- Exact frozen 64-token output within every run and across all seven runs; identical `runDigest` within each repeated arm.
- Complete 47/47 windows after 16 warmup steps starting at measured position 272 on all ranks.
- Initial/final swap 0 B and `hostPagesSwappedOut` 0 on every rank; peak footprint within 5,368,709,120 bytes/node in every run.
- Raw per-rank JSON/log evidence for all seven runs is in `benchmark/results/2026-12-04/` under the `cache-capacity-ab-b6c8-1796356876` prefix; the strict analyzer input is `run-summaries-b6c8.jsonl`; orchestration logs are listed in the summary JSON.

## Provenance note

An earlier draft enrichment for this experiment hardcoded the `9676ca14` binary SHA-256 (`128f0f2e…`). The runs actually executed the hardened binary `b6c8f12b…` (receipt commit `404faa53`), as recorded by each run's preflight and by `bin/ttdd.build-receipt.json`. The enrichment now derives the identity from the experiment script and asserts it against the build receipt; the summary JSON carries `b6c8f12b…`/`404faa53`. The earlier analysis output with the wrong hash is not evidence and is superseded by this report.

## Raw output contract

The companion JSON contains the exact 64-token array, footprint, `experts.load`, measured wall time, initial/final swap, `hostPagesSwappedOut`, and `runDigest` for every run/rank, plus the strict validation flags and paired statistics.
