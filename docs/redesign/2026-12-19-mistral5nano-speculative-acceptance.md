# Mistral 5 Nano — speculative draft acceptance evaluation

Date: 2026-12-19

## Method

Canonical prompt token count: 26 (`1,36,3745,69242,...`). The verified greedy
canonical output is 64 tokens (`34,1073,2731,14852,...`). A zero-cost n-gram
prompt-lookup draft was simulated against that target sequence:

- At each target position, take the suffix of the full prefix of length `n`
  and find the latest earlier occurrence; draft the following token.
- Report how many positions had a draft and how often the draft matched the
  actual greedy target.
- Both prompt-only and full-prefix search scopes were tested.

## Results

| n | Scope | Positions with draft | Matches | Match rate |
|---:|---|---:|---:|---:|
| 1 | prompt | 21 / 64 | 14 | 66.7% |
| 1 | prefix | 30 / 64 | 14 | 46.7% |
| 2 | prompt | 15 / 64 | 12 | 80.0% |
| 2 | prefix | 16 / 64 | 12 | 75.0% |
| 3 | prompt | 12 / 64 | 9 | 75.0% |
| 4 | prompt | 9 / 64 | 7 | 77.8% |
| 5 | prompt | 7 / 64 | 6 | 85.7% |

## Conclusion

The zero-cost n-gram draft is accurate when it fires, but coverage is low:
the best practical setting (n=2) covers only 15 of 64 target positions (23%).
n=1 covers 30 positions but only 47% match. This is not enough to justify a
speculative rewrite by itself, especially because verification still needs a
second forward pass/batch and the current paired prototype verifies two
**independent requests**, not two positions of one sequence.

A real draft model or an MTP-style head would be required. MTP is already
dropped (all K=1/2/3 configurations were slower). No speculative implementation
was added.
