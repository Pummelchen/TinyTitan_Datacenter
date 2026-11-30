# M3-2 real local V3 package report — 2026-11-29

## Result

**Local Phase A pack: PASS.** Four real node packages were produced and passed strict loader, cluster, and post-publication verification. No nodes were contacted and no inference ran.

- Implementation: `5f533a56` and `4cc5a411`
- Tests: `swift test --no-parallel`, **75 tests, 0 failures, zero warnings**
- Source: `models/qwen3.8-flash-next_125B_A6B_4E-8R-16N`
- Source manifest SHA-256: `061fbb54ee96024265a5aa820b08add10ff3e0f1281c861ef77258cd7cb5828b`
- Output: `models/qwen38-flash-next-hybrid/node1` through `node4` (gitignored)
- Background wall time including release build, source verification, packing, hashing, and two strict output verification passes: **694.089 s**
- Final log markers: `strictVerification 4/4`, `postPublicationVerification 4/4`, `pack complete: 4 verified packages`
- Staging directories after publication: **0**

Command:

```bash
swift run -c release ttdd pack \
  --source /Users/andreborchert/Downloads/TinyTitan_Datacenter/models/qwen3.8-flash-next_125B_A6B_4E-8R-16N \
  --output /Users/andreborchert/Downloads/TinyTitan_Datacenter/models/qwen38-flash-next-hybrid
```

## Real inventory and identity

Every node package has:

- **45,194 placements** covering **24,576 routed** and **48 shared** expert slices plus dense, embedding, LM-head, PLE, tokenizer, and metadata content.
- `formatVersion = 2`, `protocolVersion = 2`, `verificationState = verified`, and the correct zero-based rank.
- The same cluster identity and node package digest set as its three peers.
- The frozen source digest above and five receipt entries: `dense.bin`, `embed_tokens.bin`, `ple_ngram.bin`, `routed_experts.bin`, and `capabilities.json`.
- `capabilities.json`: `mtpStatus = absent_unavailable`, `phaseAUsesMTP = false`, `phaseB2Ready = false`.

The real outputs passed manifest/payload identity binding and SHA-256 verification. Synthetic independent reconstruction covers every fixture component and the real-shaped GDN/QSA mappings. A second full real-source byte reconstruction was not run; real numerical/operator correctness remains Task 3/M2-3, not a packaging claim.

**2026-11-30 semantic-correction notice:** these four packages predate the per-head QSA `q_proj` placement correction. They remain historical verification evidence, not inputs for a corrected QSA run. Regenerate and strictly verify all four packages with the corrected packer before any such run; no regeneration or model execution was performed by the semantic-correction task.

## Actual physical sizes

| Node | Total bytes | Total GiB |
| --- | ---: | ---: |
| node1 | 44,784,885,560 | 41.709175 |
| node2 | 44,785,008,859 | 41.709290 |
| node3 | 44,785,048,275 | 41.709326 |
| node4 | 44,785,164,091 | 41.709434 |

The range is 41.7092–41.7094 GiB/node, about **0.55% above** the earlier 41.48 GiB estimate. The difference is physical record padding, replicated metadata, and manifest/audit content; the packer does not alter logical ownership to force byte equality.

Common payload sizes:

| Payload | Bytes per node |
| --- | ---: |
| `dense.bin` | 1,867,497,472 |
| `embed_tokens.bin` | 190,709,760 |
| `routed_experts.bin` | 17,112,760,320 |
| `ple_ngram.bin` | 25,600,065,536–25,600,278,528 (prime-sized head ranges differ) |

## Next gates

1. M2-3/Task 3: TTDD unsharded FP16 reference and separate KV8 qualification at 32K on the 24 GB MacBook.
2. M4-2: real distributed GDN/QSA one-layer gate only after reference parity and usable packages.
3. Node ingestion/distribution remains blocked until the user explicitly ends maintenance mode; then verify each package on its node under `~/Downloads/TTDD`.
4. Phase B2 MTP remains blocked because the verified source has no MTP tensors.

See `2026-11-29-m3-2-audit.md` for implementation/review findings and corrections.
