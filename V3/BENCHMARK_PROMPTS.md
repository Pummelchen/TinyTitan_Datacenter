# V3 benchmark prompts (locked optimization targets)

These are the four prompts to benchmark and optimize against for the V3
single-session and four-session-continuous-batching targets.

## Single-session (S1) target prompt
Session 0 / canonical user prompt:

```text
difference swift vs c++ in detail in 10 chapters
```

## Four-session distinct-prompt (S4-distinct) target prompts
Sessions 0..3 are prefilled independently (no prefix fork) and decoded
together in one `stepDecodeK0(activeSessions: 0..<4)` batch:

| Session | Prompt | Token count (incl. BOS) |
|---:|---|---:|
| 0 | `difference swift vs c++ in detail in 10 chapters` | 12 |
| 1 | `difference python vs c# in detail in 10 chapters` | 12 |
| 2 | `difference rust vs go in detail in 10 chapters` | 11 |
| 3 | `difference java vs kotlin in detail in 10 chapters` | 11 |

Tokens are produced with the installed `Mistral5NanoTokenizer` as
`[1] + tokenizer.encode(prompt)`.

## Targets
- S1: **>=25+ tok/s** (`<=40 ms/step`) on prompt 0.
- S4-distinct: **>=90+ tok/s aggregate** (`<=44.4 ms/step` for a 4-row batch)
  on the four distinct prompts above.

## Measurement harness
- S1/fork-S4 probe: `V3PerformanceProbeTests.testV3K0SingleAndFourSessionProbe`
  (`TTDD_V3_PROBE=1`, uses prompt 0).
- Four-session distinct-prompt probe:
  `V3PerformanceProbeTests.testV3K0FourSessionDistinctPromptsProbe`
  (`TTDD_V3_PROBE_DISTINCT=1`, uses all four prompts above, warmup 8 / steps 8
  by default, exact all-MXFP4, fast flags, zero-swap snapshots).
