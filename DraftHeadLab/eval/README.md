# eval/ — eval harness (DHT-04) and eval sets (DHT-14)

Implemented (2027-01-02): `exclusion_list.py` (**DHT-14 DONE** — build/check/canary
modes; SHA-256 of normalized text segments incl. 80-char sliding windows; parses
JSONL payloads so JSON encoding cannot defeat hash matching; canary self-test PASS:
injected eval line flagged + dropped, clean line preserved). `proxy_compare.py`
(DHT-04 comparator, tested earlier).

- Harness code lives here (built in Phase 0, before DHT-23 design per wiki §9 order).
- Pin K via `TTDD_NANO_MTP_K` for every eval; record cache state (warm/cold) per eval.
- Offline proxy = draft top-1 agreement vs PRE-CAPTURED target-model argmax
  (captured during cluster baseline sessions — a single node cannot run the 95B
  TP4 target). Relative-only metric; cluster evals are ground truth (wiki §21-E).
- Anti-Goodhart (§19-E): model selection on a validation split; final M3/M4 numbers
  on a separate never-used test split; harness version-frozen; results append-only.

## sets/

DHT-14 held-out eval sets — REAL prompts only, never synthetic. Small governance
files (manifests, hash-exclusion list) are tracked; large capture files are
gitignored (see ../.gitignore). The persistent hash-exclusion list must be applied
to every future corpus shard (DHT-10..13, DHT-21) — canary-tested per wiki §19-E.
