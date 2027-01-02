# DHT-02 smoke test results — 2027-01-02 (MacBook AB, Apple M3, 24 GiB)

Script: `pipeline/train/smoke_mlx.py` · MLX 0.33.0 · device: GPU (unified memory)
Config: dim=2048, vocab=16384, batch=8, seq=64, steps=50, Adam lr=1e-3, fp32 defaults

## Measured

| Metric | Value |
|---|---|
| Params | 67,135,488 (67.1M) |
| Steps | 50 in 9.02 s (5.5 steps/s) |
| Train throughput | ~2,839 tok/s (tiny model, small batch — not representative of head scale) |
| Peak GPU active | 1.25 GiB |
| Peak GPU cache | 0.95 GiB |
| **Peak GPU total** | **2.20 GiB = 35.2 B/param** (fp32 params + Adam m/v + grads + activations) |
| Extrapolated 400M head | **13.1 GiB peak GPU** |
| Extrapolated 200M head | ~6.6 GiB peak GPU |

## Consequences for the plan (wiki §10 memory math refinement)

1. The wiki estimate of ~14–16 B/param assumed bf16 params + fp32 master weights.
   **MLX fp32 defaults measure 35.2 B/param** — a 400M-param head needs ~13.1 GiB,
   which does NOT fit the 8 GB nodes and is tight even on this 24 GiB MacBook
   (leaves little room for OS + corpora).
2. Mitigations to implement in DHT-07 before real training:
   - bf16/fp16 parameter storage with fp32 master copy (halves param+grad bytes),
   - gradient accumulation with smaller micro-batch (cuts activation memory),
   - 8-bit optimizer fallback (already noted in wiki §10),
   - or cap the head at ~200M params (~6.6 GiB fp32, ~3–4 GiB with bf16 params).
3. MacBook (24 GiB) can host a 400M head with bf16 params; nodes (8 GiB) cannot
   without the mitigations above. PD-10 MacBook-overnight option is therefore the
   primary training site for larger heads.
4. Measurement caveat: macOS `ru_maxrss` is in bytes and does NOT track MLX GPU
   (unified memory) allocations — always use `mx.get_active_memory()` +
   `mx.get_cache_memory()` for MLX memory accounting.

Status: DHT-02 framework choice = **MLX confirmed working** (PD-10 provisional
default validated on this machine). PyTorch fallback not needed unless MLX blocks
on the real head architecture (DHT-23).
