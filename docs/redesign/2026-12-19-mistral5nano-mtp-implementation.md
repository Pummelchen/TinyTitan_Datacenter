# Mistral 5 Nano — MTP draft head implementation

Date: 2026-12-19

## Architecture confirmed from package and vLLM reference

The Mistral 5 Nano package contains a full **depth-3 sequential MTP head**,
not just a linear draft layer:

- `mtp_linear.weight` `[3072, 6144]` (replicated): Eagle input projection of
  `[norm_e(token embedding), norm_h(target hidden state)]`.
- `mtp_norm_e`, `mtp_norm_h` (megatron input norms) and final `mtp_norm`.
- One decoder block (`mtp_layers.0`) with:
  - SparseMQA: `wq`/`wo` rank-sharded, `wk`/`wv`, and a DSA indexer
    (`topk=2048`, 4 heads locally).
  - Latent MoE: `gate` 512 experts, top-10 routed experts from the separate
    `mtp_experts.bin` block, one shared expert, `shortcut_moe_pre_norm`.
- The official shortcut MoE reads the **pre-attention residual**; this was a
  vLLM correctness fix and is encoded in `Mistral5NanoMTPBlock`.
- Reference flow: target hidden + embedding of the next token -> Eagle
  projection -> single-residual SparseMQA/MoE block -> final norm -> shared
  target LM head. The MTP head has its own SparseMQA/indexer KV cache.

## Implemented this round

- `Mistral5NanoMTPWeights` / `Mistral5NanoMTPLoader`: typed loader for the MTP
  input projection, norms, SparseMQA/indexer, and routed/shared MoE weights.
- `Mistral5NanoMTPInputProjection`: real `norm_e`/`norm_h` + `mtp_linear`
  projection.
- `Mistral5NanoMTPBlock`: one MTP decoder step with its own
  `Mistral5NanoSparseMQADCP` state, pre-attention residual shortcut, MoE, and
  final norm. Positions are sequential and collectives use dedicated MTP layer
  IDs (254 attention, 253 FFN).

## Verification

- `Mistral5NanoMTPTests`: loaded the actual MTP weights; projected two 3072
  vectors through the real 3072×6144 linear; output count 3072 and finite.
  Output prefix: `[-2.3559506, -0.16953677, -1.8329761, 0.46820915]`.
- `Mistral5NanoMTPBlockTests`: ran four sequential MTP positions with the real
  block, stub collectives, and the real MTP expert block; all outputs 3072 and
  finite (40 expert cache misses over four positions).

## Not yet done

- Capture target hidden states for prompt and generated positions.
- Prefill the MTP SparseMQA/indexer KV cache with target hidden + next-token
  embeddings.
- Run the depth-3 draft loop and measure acceptance against the target.
- Integrate MTP with target verification and cache rollback; without the
  shared-sequence batch-2 verification path there is no single-stream gain yet.

The MTP loader and block are code, not just an adapter: the next step is the
target-hidden capture/prefill harness.
