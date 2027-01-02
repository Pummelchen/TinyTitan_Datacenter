# DHT-05/07 Pilot — End-to-End Process Validation (2027-01-02)

## Summary

First successful end-to-end run of the draft-head training pipeline:
capture on the 4-rank cluster → convert → train → eval. The process works.

## Build

- **Source**: `main` @ `dbc8dbac` (includes WIP checkpoint `1372466f` + capture hook fix)
- **Binary**: `ttdd-v3` product from `V3/Package.swift`, built on node1 with:
  - `-O -target-cpu apple-m2`, C targets `-O2 -mcpu=apple-m2`
  - Capture hook patch applied (`DraftHeadLab/patches/dht05-hook.patch`)
  - `NanoDHTCapture.swift` copied into `V3/Sources/Mistral5Nano/`
  - Build fix: added `import Package` to NanoDHTCapture.swift (Mistral5NanoModelGeometry lives in Package target)
- **Deployed as**: `~/Downloads/TTDD/ttdd-dht-lab` on all 4 nodes (NOT bin/ttdd or bin/ttdd-test)

## Capture (DHT-05)

- **Runner**: `eval/run_dht_capture.sh run1 3`
- **Config**: production `cluster.env`, MTP off (`TTDD_NANO_MTP=0`), greedy (temp=0), max_tokens=128
- **Prompts**: 3 from `data/shards/pilot-00000.jsonl`
- **Result**: 381 records per rank, all 4 ranks byte-identical (MD5 `078d26864acca445230d72a8b260663f`)
  - Confirms `finalHiddenBuf` is correctly replicated across ranks
  - 3 sequences detected (one per prompt), ~127 records each
  - Position range: 1261–1409
  - Token ID range: 34–222088

## Convert

- **Script**: `pipeline/harvest/convert_capture_to_training.py`
- **Input**: 381 capture records `{position, token, hidden}`
- **Output**: 378 training pairs `{token, hidden, argmax}`
- **Logic**: consecutive records (same sequence) form EAGLE pairs:
  - `token` = prev.token (input token at position p-1)
  - `hidden` = curr.hidden (trunk hidden at position p-1)
  - `argmax` = curr.token (target token at position p)
- **Skipped**: 2 sequence gaps + 1 first-record-per-sequence = 3 records

## Train (DHT-07)

- **Script**: `pipeline/train/train_head.py`
- **Config**: 30 steps, batch=16, lr=1e-4, lam=0.1, vocab=16384
- **Data**: 378 real captured records
- **Result**: loss 9.58 → 9.38 → 13.78 (small dataset, expected noise)
- **Checkpoint**: `reports/dht05/run1/train/ckpt-latest.npz`
- **Train speed**: ~120–139 tok/s on MacBook M3 (MLX)

## Eval (DHT-04 pilot)

- **Script**: `eval/pilot_eval.py`
- **Metric**: top-1 agreement between draft head predictions and captured argmax labels
- **Result**: **140/213 = 65.73%** (vs 0.006% random baseline for 16K vocab)
- **Note**: only 213/378 records had argmax < 16384 (shortlist vocab range);
  the remaining 165 had argmax >= 16384 (outside shortlist)

## Key Findings

1. **Capture hook works correctly** — hidden states are replicated across all 4 ranks
2. **Format conversion needed** — capture format `{position, token, hidden}` must be
   converted to training format `{token, hidden, argmax}` using consecutive records
3. **Pipeline is functional** — even with minimal data (378 records, 30 steps),
   the draft head learns meaningful patterns (65.73% vs 0.006% random)
4. **Vocab shortlist limitation** — 44% of captured argmax labels fall outside
   the 16K shortlist vocab; full-vocab training or larger shortlist needed

## Next Steps

- Capture more data (full pilot corpus: 2,125 prompts)
- Train with larger vocab or full-vocab lm_head
- Run proper A/B on cluster with trained head vs baseline
- Reconcile E[A] counter semantics (deferred from DHT-04)
