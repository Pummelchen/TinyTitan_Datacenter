# DHT-07 smoke results — 2027-01-02 (MacBook, M3 24 GiB, MLX 0.33.0)

`pipeline/train/train_head.py` — MLX training loop for the EAGLE-hybrid draft head
(architecture mirrors production per DHT-23 design note §1: embedding + Dual-RMSNorm
concat → mtp_linear → residual expert block → shortlist lm_head; loss = argmax CE +
λ·hidden-MSE per DHT-23 §3/§4).

## Smoke run (synthetic data, NOT real training)

Command: `--synthetic --synthetic-records 512 --steps 30 --batch 16 --vocab 4096`

- Loss finite and decreasing across resume boundary: 8.44 (step 10) → 9.13 (step 30,
  first run) → **0.25 (step 40) → 0.17 (step 50, resumed run)** — the head learns the
  synthetic argmax task.
- Checkpoint/resume verified: `--resume ckpt-latest.npz` restored step 30 and continued
  to 50; weights + optimizer state + step all restored.
- Train throughput measured: ~350–440 tok/s on this tiny config (feeds DHT-22
  throttling math; real rates need real shard shapes).
- GPU memory tracked via `mx.get_active_memory()`/`mx.get_cache_memory()` (DHT-02 lesson):
  0.48 GiB active for this small config.

## Bugs found & fixed during smoke (recorded for audit)

1. `nn.silu()` → `nn.SiLU()` (MLX 0.33 API).
2. `mx.tree_map` does not exist → `from mlx.utils import tree_map`.
3. `mx.savez` cannot store a JSON string (`std::bad_cast`) → config written as sidecar
   `.config.json`; arrays flattened with `tree_flatten`/`tree_unflatten` under `w.`/`o.`
   prefixes.
4. **NaN gradients (data-dependent)**: `synthetic_records` drew token IDs/argmax labels
   from `[0, 16384)` while the smoke model used `--vocab 4096` → out-of-range embedding
   lookups and CE targets produced all-NaN gradients. Fixed by parameterizing
   `synthetic_records(n, vocab)`; lesson recorded: always validate label/ID ranges
   against model vocab in the DHT-26 artifact validator too.

## Deferred (needs nodes / real data)

- True train tok/s on real harvest shards (DHT-05 capture format).
- bf16 params + grad-accum memory mitigation measurement at realistic head size
  (DHT-02: 400M head = 13.1 GiB fp32 — does not fit 8 GB nodes; MacBook 24 GiB can).
- Init from shipped weights (PD-13 provisional-yes): needs the MXFP4→BF16 reverse
  converter (DHT-08).
