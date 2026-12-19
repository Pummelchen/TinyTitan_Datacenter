# Mistral 5 Nano — adjacent-token expert route overlap

Date: 2026-12-19

## Method

Added an opt-in `MISTRAL5NANO_ROUTE_TRACE=1` trace in the MoE block executor
(`MISTRAL_ROUTE pos=… block=… ids=…`). Ran the canonical 64-token prompt on all
four ranks with the trace enabled and compared the top-10 expert sets of
adjacent generated-token positions (positions 26..87, 28 MoE blocks).

## Result

- 1,736 adjacent-position/block pairs
- Mean intersection: **3.187 / 10** experts (31.9%)
- Mean union: **16.813 / 20**
- Histogram of intersection sizes:

| Shared experts | Pairs |
|---:|---:|
| 0 | 263 |
| 1 | 269 |
| 2 | 241 |
| 3 | 218 |
| 4 | 217 |
| 5 | 189 |
| 6 | 158 |
| 7 | 102 |
| 8 | 61 |
| 9 | 15 |
| 10 | 3 |

## Implication

A shared-sequence batch-2 MoE kernel could read the union of two tokens' experts
and reuse the overlapping records, saving about **16%** of expert-record reads
(20 → 16.81), not 50%. The benefit is modest relative to the current expert I/O
tax and does not by itself offset the low coverage of the zero-cost speculative
draft (best n=2 covered 15/64 positions). It also does not account for the
additional batching complexity in the expert compute.

Batched attention/dense-FFN and a real draft model remain the larger unknowns.
No MoE batching kernel was added based on this measurement.
