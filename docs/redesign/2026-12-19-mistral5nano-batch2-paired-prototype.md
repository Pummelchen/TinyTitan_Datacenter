# Mistral 5 Nano — batch-2 paired-allreduce prototype

Date: 2026-12-19

## What was added

- `Mistral5NanoPairedCoordinator` in
  `Sources/Mistral5Nano/Mistral5NanoPairedCollectives.swift`.
- `--paired-requests 2` in `run-mistral`.

The prototype runs **two identical greedy requests concurrently** in one
process per rank. The two models share block/top-level weights and the expert
record cache, but have separate KV/executor state and Metal contexts. A
coordinator fuses matching all-reduce calls into the transport's exact
`allReduceFP32Pair` path when both payloads fit the inline limit. Large payloads
(notably batched prefill embeddings) fall back to two ordered single
all-reduces. Other collectives are executed in deterministic slot order.
`MISTRAL5NANO_DISABLE_PAIR=1` forces the fallback for A/B measurement.

This is a batch-2 **transport** prototype, not batched attention/MoE/FFN
kernels. It does not change single-stream throughput.

## Correctness

Canonical 8-token test, all four ranks, both requests identical:

`[34, 1073, 2731, 14852, 1376, 3236, 1058, 1418]`

The 64-token runs also produced identical token streams in both requests and
matched the single-request stream start `[34, 1073, 2731, 14852]`. Max resident
footprint was ~2.63–2.64 GB at 64 tokens, under the node cap.

## 64-token throughput

| Mode | Per-request decode | Aggregate decode | Prefill/request |
|---|---:|---:|---:|
| single | 9.456 tok/s | 9.456 tok/s | 3.554 s |
| paired, pair on | 6.748 | 13.497 | 4.411 s |
| paired, pair off | 6.488 | 12.975 | 4.562 s |
| single | 9.639 tok/s | 9.639 tok/s | 3.481 s |
| paired, pair on | 6.679 | 13.358 | 4.465 s |
| paired, pair off | 6.365 | 12.729 | 4.714 s |

- Batch-2 aggregate throughput is ~13.36–13.50 tok/s, **~38% above the
  single-request 9.46–9.64 tok/s**.
- The exact paired all-reduce itself contributes ~0.42–0.52 tok/s aggregate
  (about 4%) versus paired mode with pairing disabled. This is smaller than the
  isolated transport gain because the two single-token model contexts still
  contend for GPU/CPU and the output argmax collectives are serialized.
- Prefill is reported per request; both requests run concurrently.

## Limit

Because both requests are identical, this does not measure single-stream
speedup and does not use speculative draft tokens. Reaching 12 tok/s on one
stream still requires either batched model kernels for a shared-sequence
batch-2/speculative path or a draft/verification scheme. The prototype proves
the paired protocol can be integrated and gives a measured batch-2 throughput
baseline.

## Worker P-core pinning A/B

The two batch-2 request workers were optionally pinned to P-cores via
`MISTRAL5NANO_PAIRED_PIN_WORKERS=1` (affinity tags 2 and 3).

| Pin | Decode each | Aggregate |
|---|---:|---:|
| off | 6.729 / 6.766 | 13.458 / 13.533 |
| on | 6.765 / 6.672 | 13.530 / 13.343 |

Pinning is neutral; it remains opt-in and default-off.

## Shared Metal context A/B

`MISTRAL5NANO_PAIRED_SHARED_CONTEXT=1` makes both requests use one
`MetalContext`/command queue.

| Shared context | Decode each | Aggregate | Peak RSS |
|---|---|---:|---:|
| off | 6.557 / 6.738 | 13.114 / 13.475 | 2.46–2.65 GB |
| on | 6.717 / 6.630 | 13.434 / 13.260 | 2.45–2.47 GB |

Throughput is neutral; shared context slightly reduces memory but is not a
performance gain. It remains opt-in and default-off.
