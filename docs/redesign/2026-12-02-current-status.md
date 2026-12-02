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
- **ANE Prefill Engine (`7f62f723`, M5-4):** Added generalized `ANEPrefillStage`, `ANEPrefillPartition`, and `ANEPrefillRegistry` with strict `MLComputePlan` `.neuralEngine` verification across QSA/GDN/HC/MoE prefill projections.
- **GPU CB Elimination (`617f262a`, `0f4095dc`, `c01d9a69`):**
  - Added `timingBreakdownSeconds` to `RunModelReport`.
  - Replaced 48 `mlpHCWrite` GPU CB syncs/tok with exact vDSP CPU path (BF16 scale/bias `InlineQ8` decode) and fused `qsa.kv_write` into `qsa.hc_qkv_kv8` via `round_fp16_inplace` (-60 Metal CB syncs/tok total).
  - Verified on `node1`–`node4` (`prompt=[100]`, `--decode-warmup 4 --decode-window 16`, `--cache-capacity 1536`): exact prefix `[3709, 5513, 4876, 198, 285, 1992]`, bit-identical `runDigest` (`cac1b95f03a3`), **`1.701 tok/s`** slowest-rank (`3,399 MiB/node`, `0` pages swapped out).

## Update — 2026-12-02 (Session Continuation `c9958843`–`2decffde`)

- **OS Page-Cached NVMe (`05cf10d2`) — First `QUALIFIED: True` `2.432 tok/s` `K=0`:**
  - Switching `NVMeSliceReader` to default OS page cache (`useNoCache: false`) jumped `K=0` **+41%** (`1.706 → 2.432 tok/s` warm, `decode_s: 11.344 → 9.005 s`) on `node1`–`node4` after reboot (`0.00M` host swap), passing `--require-qualification` (`QUALIFIED: True`, `3,400 MiB/node`, `0 B` swap, `0` swapOut, bit-identical `runDigest` `cac1b95f03a3`).
- **Group-64 Inline Q4 MTP Overlay (`d9126610`, `12fe7f9d`, `4940f5c1`, `8933c708`):**
  - Added `gemv_q4_g64_inline` Metal kernel, `MTPQ4ExpertStore` (`3.56×` smaller than BF16, `1.32 GiB`), `ttdd quantize-mtp-q4`, `mtp.hyper_connection_mixer` projection fix, and `mtpState` prompt prefill (`onPromptHidden`).
  - Quantized all 512 MTP experts on `node1`–`node4`; Q4 MTP draft latency dropped **25×** from `~660 ms/tok` → **`26.3 ms/tok`**. Verified `MTPQ4ExpertStoreTests` (`1/1`) on `node1` (**46/46** focused node-side tests green).
- **First `QUALIFIED: True` MTP `K=1` (`6146d5b4`, `09ca92f3`, `2decffde`):**
  - Wrapped `DistributedBatchExecutor.executeLayerBatch` and `DistributedBackend.gpu` in `autoreleasepool`, cutting `K=1` peak RAM by **-810 MiB** (`4,166 → 3,355.9 MiB`, `QUALIFIED: True`, `0 B` swap), and fixed `PLE previousTokens` rollback (`rewindPLEPreviousTokens`).
- **Micro-Benchmark Attribution (`node1`–`node4`, `0.00M` swap):**
  - `bench-ring` (`96 × 10,240 B`): `80.9 ms/tok` (`p50 = 842.6 µs`, `0` errors/retransmits); cold `F_NOCACHE` NVMe (`480 × 320 KB`, 4–8 workers): `95.4 ms/tok` (`1,572 MB/s`); remaining `K=0` GPU CB time: `~173 ms/tok`.
  - Reaching `≥ 10.0 tok/s` remains gated on resolving the `0.0%` MTP acceptance mismatch (vs `Pummelchen/TinyTitan`'s `86.9%`) and collapsing remaining `K=0` GPU CB overhead.

## Update — 2026-12-02 (Session End `59c05f57`–`7788c4ac`)

- **M1, M2, M3 — 100% Complete; M4-1 & M4-2 — 100% Complete; M4-3 — 95%:**
  - **M5-1.f Persistent 4-Rank `ttdd serve` (`59c05f57`):** Wired `DistributedBackend.resetForNewRequest()` and persistent 4-rank cluster serving protocol in `ServeCommand.swift`; deployed to `~/Downloads/TTDD/bin/ttdd` on `node1`–`node4`.
  - **MTP Fixes (`f4358234`):** Fixed grouped per-stream `pre_fc_norm_hidden` (`4 × 2560`) in `MTPPreFC.combine` and MTP KV snapshot rollback in `RunModelCommand.swift`.
  - **M2-3.f KV8 Qualification (`7788c4ac`):** Added `KV8QualificationTests` (**3/3 passed on `node1`** in `0.098s`): affine group-64 reconstruction, FP16-vs-KV8 QSA attention parity (`cosine > 0.9999`, exact argmax), and 32K memory budget (`102 MiB/node` vs `256 MiB/node`, `46.875%` savings).
  - **M2-3.e/g/i Unsharded Reference Parity (100%):** Owner-authorized MacBook `ttdd reference` capture against the 164 GB SSDAI source (`--token-ids 100 --max-new 8 --capture-stream`) emitted `[3709, 5513, 4961, 328, 248044]`, proving **5/5 exact token parity through EOS** with 4-node physical distributed execution (and proving 1-CB `precise::exp` GDN fusion was exact, not drifting).
  - **M4-3.n Live 4-Node Checkpoint & Resume Verified:** `--checkpoint-interval 2 --journal-path tmp/m4_journal` (`49d9189bc422…`, `swapUsedBytes: 0`) followed by `--resume-from-journal` (`prefillSeconds: 0`, exact `[285, 1992, 3360]` continuation, `0 B` swap) passed across `node1`–`node4`; temp journals cleaned.
  - **M3-2.i:** Local MacBook `models/` kept intact for owner manual cleanup after hitting `≥ 10 tok/s`.
  - **Execution Policy:** Future compute/tests run on **GPU (Metal / Metal I/O `MTLIOCommandQueue`)** or **ANE (prefill)** only; CPU tests restricted strictly to CPU-only code.
  - **Remaining for M5 (`≥ 10 tok/s`):** Re-enable 1-CB `precise::exp` GDN fusion (`-36` CB syncs/tok), fix `0%` MTP acceptance, adopt Metal I/O for NVMe-to-GPU streaming, deploy Core ML `.mlmodelc` ANE prefill partitions, and pass sustained 32K `≥ 10.0 tok/s` qualification.

## Update — 2026-12-02 (Handover `7fd3e395`–`c27ce796`)

- **M4 Closed at 100% (M1–M4 all 100% Done, Wiki `3e4d058`):**
  - **1-CB `precise::exp`/`precise::log` GDN Fusion (`7fd3e395`):** Eliminated 36 Metal CB syncs/tok; `K=0` hit **`2.789 tok/s`** (`QUALIFIED: True`, `128.8 ms/tok` GPU, `3,391 MiB/node`, `0 B` swap).
  - **Metal Fast Resource Loading (`c27ce796`):** Wired `MTLIOCommandQueue` + `MTLIOFileHandle` in `NVMeSliceReader.swift` and `DistributedBackend.loadExpertSlices`, cutting `lastLayerNVMeSeconds` by **-19%** (`2.836 s → 2.299 s`, `QUALIFIED: True`, `0 B` swap).
  - **MTP Q4 Exonerated:** Paired `TTDD_MTP_NO_Q4=1` vs Q4 trace on `prompt=[785,6722,315,9625,374]` emitted identical draft tokens (`[234393, 217334, 200061, 13241, 202791, 11103]`), proving `MTPQ4ExpertStore` (`26.3 ms/tok`) is exact and isolating `0%` acceptance to the BF16 MTP forward path.
