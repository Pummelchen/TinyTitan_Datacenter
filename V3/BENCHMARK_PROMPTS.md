# V3 benchmark prompts (locked optimization targets)

These are the prompts to benchmark and optimize against for the V3
single-session and two-session-continuous-batching targets. The historical
four-session suite is retained below as a diagnostic extension.

## Single-session (S1) target prompt
Session 0 / canonical user prompt:

```text
difference swift vs c++ in detail in 10 chapters
```

## Two-session distinct-prompt (S2-distinct) target prompts — OFFICIAL HARD GATE
Sessions 0..1 are prefilled independently (no prefix fork) and decoded
together in one `stepDecodeK0(activeSessions: 0..<2)` batch:

| Session | Prompt | Token count (incl. BOS) |
|---:|---|---:|
| 0 | `difference swift vs c++ in detail in 10 chapters` | 12 |
| 1 | `difference python vs c# in detail in 10 chapters` | 12 |

Historical four-session diagnostic prompts (sessions 2..3, not the official gate):

| Session | Prompt | Token count (incl. BOS) |
|---:|---|---:|
| 2 | `difference rust vs go in detail in 10 chapters` | 11 |
| 3 | `difference java vs kotlin in detail in 10 chapters` | 11 |

Tokens are produced with the installed `Mistral5NanoTokenizer` as
`[1] + tokenizer.encode(prompt)`.

## Targets
- S1: **>=25+ tok/s** (`<=40 ms/step`) on prompt 0.
- S2-distinct: **>=45+ tok/s aggregate** (`<=44.4 ms/step` for a 2-row batch)
  on the two official distinct prompts above.
- Historical S4-distinct (diagnostic only): `>=90+ tok/s aggregate`
  (`<=44.4 ms/step` for a 4-row batch) on all four prompts.

## Measurement harness
- S1/fork-S4 probe: `V3PerformanceProbeTests.testV3K0SingleAndFourSessionProbe`
  (`TTDD_V3_PROBE=1`, uses prompt 0).
- Two-session distinct-prompt probe (official):
  `V3PerformanceProbeTests.testV3K0TwoSessionDistinctPromptsProbe`
  (`TTDD_V3_PROBE_S2_DISTINCT=1`, uses prompts 0..1 above, warmup 8 / steps 8
  by default, exact all-MXFP4, fast flags, zero-swap snapshots).
- Historical four-session distinct-prompt probe:
  `V3PerformanceProbeTests.testV3K0FourSessionDistinctPromptsProbe`
  (`TTDD_V3_PROBE_DISTINCT=1`, uses all four prompts above).
