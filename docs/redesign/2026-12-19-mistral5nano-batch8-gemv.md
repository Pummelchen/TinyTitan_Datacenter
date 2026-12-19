# Mistral 5 Nano — batch8+ track and verification-waste work

Date: 2026-12-19

Approved directions:

1. Batch8+ target kernels extending the batch4 path
2. Deeper MoE expert batching/overlap to lower per-token target cost
3. Verification/acceptance that avoids rejected-draft waste

## Batch8 GEMV

`Mistral5NanoBatch8GEMV` reads each weight row once across eight inputs.

Real LM-head weights, rows 65,536, columns 3,072:

- Eight single GEMVs: 35.70 ms
- One batch8 GEMV: **10.03 ms**
- Speedup: **3.56×**
- Max diff: **0.0**

Per-token cost was ~1.25 ms for batch8 versus ~1.16 ms for batch4.

After restructuring the vector path to load the eight input vectors once per
k-block and accumulate four rows:

- One batch8 GEMV: **5.81 ms**
- Eight single GEMVs: **35.76 ms**
- Speedup: **6.15×**
- Per token: **~0.73 ms** vs ~1.16 ms for batch4
- Max diff: **0.0**

No batch8 FFN/MoE/GDP/sparse/block/model path exists yet.
