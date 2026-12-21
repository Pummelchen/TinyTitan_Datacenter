# Mistral 5 Nano — two-input BF16 GEMV batched kernel

Date: 2026-12-19

## What was added

`Mistral5NanoBatch2GEMV` (+ `gemv_bf16_batch2` shader) computes two output
vectors from one BF16 weight matrix, loading each weight row once and dotting
it with both request vectors. The dispatch is the same 16-rows-per-threadgroup
layout as the single GEMV.

It is the first actual batched kernel for the batch-2 path. The existing
single-request model path is unchanged.

## Measurement

Tested with the real Mistral LM-head weights (`65536 × 3072`, 402 MiB BF16) and
two deterministic random hidden vectors, after warm-up. `pair_ms` is two separate
`Mistral5NanoBF16LinearKernel.gemv` calls; `batch_ms` is one batch2 call.

| Run | Two single GEMVs | Batch2 GEMV | Speedup | Max output diff |
|---|---:|---:|---:|---:|
| 1 | 9.050 ms | 4.872 ms | 1.86× | 0.0 |
| 2 | 8.891 ms | 4.755 ms | 1.87× | 0.0 |

The output is bit-exact. This is a kernel-level gain; it has not yet been wired
into the paired model's LM-head execution, so the measured batch-2 throughput
(13.1–13.5 aggregate tok/s) is unchanged for now.

## Implication

Batched GEMV works and roughly halves weight bandwidth for two independent
requests. The LM head alone could save ~4.1–4.2 ms per token pair. Applying it
end-to-end requires exposing each model's final hidden stream and running a
shared batch2 LM head before the per-request argmax; batched attention/MoE/FFN
kernels and a shared-sequence speculative path remain separate work.

## End-to-end batch2 LM-head wiring (opt-in, negative)

The shared `Mistral5NanoBatch2LMHead` and `Mistral5NanoPairedLogitsCoordinator`
were wired into the paired runner behind `MISTRAL5NANO_PAIRED_BATCHED_LMHEAD=1`
and A/B tested at 64 tokens.

| Batched LM head | Decode each | Aggregate | Prefill |
|---|---:|---:|---:|
| off | 6.733 / 6.677 | 13.467 / 13.355 | 4.442 / 4.589 |
| on | 6.573 / 4.698 | 13.145 / 9.396 | 4.694 / 5.930 |

Token streams remained identical, but the shared LM head was slower end-to-end.
The two per-model LM heads already run concurrently on separate Metal contexts;
scheduling one shared LM head serializes both final readouts and removes that
concurrency. The 1.87× sequential-kernel gain is therefore not a paired-model
gain. Default remains off; the kernel remains a standalone prototype.

The supervisor `.real` backup was also repaired from `baseline-src` after a
restore-script copy mistake; TTDD was brought back to ready on all ranks.
