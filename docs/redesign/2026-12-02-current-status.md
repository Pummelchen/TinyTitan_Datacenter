# TTDD current implementation and qualification status — 2026-12-02

This is the current status summary. Dated design and benchmark documents remain historical evidence; where their status banners conflict with this page, this page describes the later implementation. Revision identifiers below pin the evidence for each result.

## Implemented and published

- Four verified V3 base packages and BF16 MTP-only overlays are deployed on their respective nodes. Every source-file SHA-256 matched after distribution.
- TB4Net is the only production transport. The legacy TCP ring was removed. Exact physical all-reduce/all-gather behavior and latency/throughput ledgers are published; no Wi-Fi/LAN/USB fallback is permitted.
- A full 48-layer `ttdd run` CLI exists. It uses one shared production backend/executor/transport, validates all four manifests over the authenticated ring before backend startup, supports raw prompt tokens, bounded generation, stop tokens, explicit bounded checkpoints, and coordinated abort.
- The runner includes cached LM-head storage, direct NVMe expert reads, fused/batched Metal work, predictive prefetch, batched prefill, MTP draft-head loading/primitives, checkpoint identity agreement, and cross-rank decode-window/resource reports.
- The parity pipeline supports normalized JSON, frozen TT directories, bounded JSONL streams with tensors, and exact UInt32 PLE row IDs. Distributed observations cover HC stages, raw router logits, routes, QSA scores/selections, PLE IDs, and exact rotated-slice routed activations.
- One rank-local layer-3 QSA query/gate projection has been exported to Core ML and qualified on node4's ANE. All other distributed ANE prefill partitions remain unqualified.

## Physical four-node result and reference mismatch

A candidate with four-manifest startup exchange completed the physical 48-layer model over TB4Net. Prompt `[100]`, `--max-tokens 12`, cache capacity 1536 produced `[3709, 1, 248046]` on every rank, ending after two timed decode steps at **1.711 tok/s**. The frozen TT second token is `5513`; correctness therefore fails.

The sampled physical peaks were 3,544,648,656–3,550,055,376 bytes/node, below the current **4,096 MiB / 4,294,967,296-byte** limit. However, every node already had nonzero host swap before launch. Neither zero-swap nor sustained 32K qualification passes. Do not weaken the zero-swap requirement or attribute pre-existing daemon swap to TTDD without evidence.

## Decisive A/B evidence

Two fresh, reproducibly built runs of `0d99dd7b` used binary SHA-256 `bc0e473be7065981bb432f12082469c35bec935f83853b34dadd066a40b0a8f0` and produced exactly:

```text
[3709, 5513, 4961, 328, 248044]
```

The recorded legacy whole-decode rates were 0.981415 and 1.068686 tok/s. Token 2 matches the frozen TT reference; later tokens establish build repeatability only, not an independent TT reference.

The resumed physical A/B evidence is:

| Arm | Result | Legacy whole-decode tok/s |
| --- | --- | ---: |
| B1 `c797802e` | Failed during distributed execution; visible peer abort/UDP errors do not identify the initiating error | — |
| B2 `c797802e` | `[3709, 1, 248045, 1, 11069, 328, 248044]` | 1.318593 |
| HEAD1 `beca7973` | Same sequence as B2 | 1.559995 |
| HEAD2 `beca7973` | Same sequence as B2 | 1.508426 |
| Current `1016cf74` | `[3709, 5513, 4876, 198, 285, 1992, 3360, 4497, 36016, 1174, 198, 285]` | 1.426529 |

B2 and both HEAD arms reproduced the token-2 regression after the matching `0d99dd7b` baseline. Read-only numerical audit identified GDN Q/K preparation in `3e73ea5b` (FMA + `rsqrt` versus the baseline scalar sum + `1/sqrt`) as the first discriminator. A direct test on node2 then matched all 1,024 Q/K outputs bit-for-bit against the baseline, including mixed magnitudes and FP16 midpoint cases. That change is therefore exonerated and no production edit was made.

The corrected current-main run restores the frozen two-token TT prefix **`3709,5513`**. Its binary SHA-256 is `e3ac57ee6309442f519a1ee83fb8d2bae7ea29177540dabc9612377507499823`; every rank emitted the same 12 tokens. Later tokens differ from the old baseline, but no independent TT reference beyond token 2 exists, so those differences are not classified as correctness failures or passes. This short run has an incomplete measurement window, pre-existing nonzero host swap, and no 32K or 10+ tok/s qualification.

## Integrated build and test state

The fresh source-free `current-1016` test bundles for `1016cf74` completed on `node4` (`2026-12-02 09:55:30 WIB`): Core 13, Package 22, Transport 15, MetalBackend 25 with 2 skips, Packer 82 with 2 skips, Runtime 204 (`2716 s`), and TB4Net behavioral 21 (**382 behavioral tests passed, 4 skipped, 0 behavioral failures**). The two `TB4NetImportTests` source-inventory cases require the MacBook source tree and are not node-runtime failures.

The nodes' ordinary `bin/ttdd` and receipt remain the older attested `1fae3777` build. Rebuild, attest, and redeploy final `main` only after parity and integrated tests pass.

## GDN arithmetic correction

The direct Q/K test exonerated the FMA/`rsqrt` normalization change. A separate decay/beta comparison did find real mismatch: 10/12 decay and 3/12 beta cases differed, and the two-position probe changed 15,738/16,384 recurrent FP32 state values. The production path now computes only those two values using the baseline Swift formulas before recurrence, with the original FP16/BF16 boundaries and no shader diff. Node2's direct, recurrence, Q/K, and existing GDN tests pass. The physical `1016cf74` four-node regression then restored frozen token 2 to `5513` on every rank. This validates the decisive reference prefix, not longer-token parity, sustained performance, or 32K qualification. See [GDN arithmetic evidence](2026-12-02-gdn-arithmetic.md).

## Batch and checkpoint corrections

The integrated audit's placeholder-decision and checkpoint-identity defects are corrected. Batched prefill now computes actual per-position decisions without changing final-token stop semantics; imported production checkpoints require complete matching identities; journal IDs canonically cover configuration, schema, descriptors, state, residual, and cluster certificate. Node3 passed 27 runner + 9 production-runner + 4 journal tests (40 total). Fresh review found no critical/important issues. These are synthetic/source-free bundle results, not real distributed numerical parity or physical recovery evidence.

## Reference tooling boundary

`tools/tt-node-reference` pins TT `f8c996d8`. The builder now keys prepared source by the pinned revision and every overlay/helper hash, reconstructs and recursively compares the expected tree on every invocation, rejects modified source and prepared-source symlink escapes, requires containment under `~/Downloads/TTDD`, and disables remote Git transport and automatic dependency resolution. Memoized page-aligned tensor windows retain one mapping/Metal buffer per distinct window and use `POSIX_MADV_RANDOM`; arithmetic and kernel selection are unchanged.

Node1 passed all 6 builder/overlay tests, including a RED/GREEN prepared-source symlink regression, plus the focused TensorWindow and real mmap/Metal ResidentBuffer tests. Building TT on the MacBook and deploying only its binary is permitted, but capture still requires the full unsharded SSDAI source on a node. That source remains on the MacBook (164 GB); node1 has only its 47 GB rank package/overlay and about 122 GiB free after cleanup, insufficient to hold both installations. No production package may be sacrificed to bypass this constraint. Actual overlay application, release compilation, and capture therefore remain unverified pending a viable storage/reference plan. Prepared-source/build directories persist per input key without eviction, and memoized mappings live for the buffer lifetime. No new valid reference capture exists.

No valid longer TT reference exists. In particular, token sequences beyond the two stored TT tokens are build-vs-build evidence only. New local MacBook captures/tests/inference are prohibited; reference production must run on nodes with all project paths under `~/Downloads/TTDD`.

## Next qualification order

1. Complete the fresh integrated suite for current `main`. The physical prompt-`[100]` regression has restored frozen token 2 to `5513`; do not extrapolate it beyond the two-token reference.
2. Complete real GDN/QSA/PLE and repeated FP16 parity using a permitted node-only reference method, then separately qualify KV8. Sparse inputs still require a sequential-state design; skipping stateful positions is invalid.
3. Qualify complete 32K prefill/decode windows with correct outputs, checkpoint/recovery, ≤4,096 MiB physical footprint, and zero swap on every node.
4. Complete all required ANE prefill partitions, then qualify predictive prefetch and real MTP K=1 before K=2–3. Accept 10+ tok/s only with all gates green in the same configuration.
5. Add the OpenAI-compatible endpoint only after the underlying runner is qualified: tokenizer/detokenization, readiness, serialized sessions, request distribution, bounded errors, and SSE streaming.

Before every distributed run, verify console/login state, all ring peers, fans, Tailscale, Wi-Fi/default route, memory/swap, and live processes on every node. Never run a degraded three-node cluster.

## Update — 2026-12-02 (Session Continuation `3481733d`–`c01d9a69`)

- **MTP Memory & Rollback (`7d7d61af`, `c11eeef5`, `a45d4340`):**
  - Fixed per-call `MTLBuffer` leak in `MTPBF16TensorAdapter` (reusable scratch buffers + `autoreleasepool`), cutting `K=1` peak from `5,116 MiB` → `4,129 MiB` and `K=2` peak from `7,944 MiB` (`168,996` swap-out pages) → `4,346 MiB` (`0` swap-out pages).
  - Replaced 48-layer mismatch replay in `DistributedModelRunner.verifySpeculative` with O(1) per-token GDN/PLE state rollback.
  - Added 1D norm caching and a bounded 32-slot LRU GPU expert cache in `MTPBF16TensorAdapter` (`K=1` improved from `0.645` → `0.829 tok/s`).
- **OpenAI HTTP Ingress (`398b65ed`, M5-1.f):** Wired `ttdd serve` (`ServeCommand.swift`) connecting `OpenAIHTTPServer`, `OpenAIClusterRouter`, and `QwenRawTokenizer`.
  During node qualification, start the HTTP listener on rank 0. Supply
  `--packages` with the node's package root and explicitly set `--tokenizer`
  to the local model tokenizer folder. The pinned loader expects a
  [model folder](https://github.com/huggingface/swift-transformers/blob/2fa33e1f5e7131a7fc64c28e6d161dcec0d24820/Sources/Tokenizers/Tokenizer.swift#L908-L925);
  the current default builds a `tokenizer.json` file path. The listener binds
  to `127.0.0.1:8080` by default. Treat a successful `/ready` as local
  ingress readiness: the current serve command supplies a constant readiness
  callback, so the physical ring still needs its own qualification.
- **ANE Prefill Engine (`7f62f723`, M5-4):** Added generalized `ANEPrefillStage`, `ANEPrefillPartition`, and `ANEPrefillRegistry` with strict `MLComputePlan` `.neuralEngine` verification across QSA/GDN/HC/MoE prefill projections.
- **GPU CB Elimination (`617f262a`, `0f4095dc`, `c01d9a69`):**
  - Added `timingBreakdownSeconds` to `RunModelReport`.
  - Replaced 48 `mlpHCWrite` GPU CB syncs/tok with exact vDSP CPU path (BF16 scale/bias `InlineQ8` decode) and fused `qsa.kv_write` into `qsa.hc_qkv_kv8` via `round_fp16_inplace` (-60 Metal CB syncs/tok total).
  - Verified on `node1`–`node4` (`prompt=[100]`, `--decode-warmup 4 --decode-window 16`, `--cache-capacity 1536`): exact prefix `[3709, 5513, 4876, 198, 285, 1992]`, bit-identical `runDigest` (`cac1b95f03a3`), **`1.701 tok/s`** slowest-rank (`3,399 MiB/node`, `0` pages swapped out).
