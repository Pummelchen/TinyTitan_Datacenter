# BF16 MTP-only overlay packages — 2026-11-30

## Purpose and result

TTDD supports four deterministic MTP-only overlay packages. They add the separate 31-tensor BF16 draft-head artifact to an already verified four-package base cluster without copying base weights, tokenizer data, PLE tables, or routed/shared experts. This is a packaging and validation feature only: draft execution remains open and `phaseB2Ready` remains `false`.

## Identity and on-disk format

Each `node1`…`node4` overlay contains exactly the authenticated payload/metadata set:

- `manifest.json`: overlay format 1, node/rank, all 31 MTP placements, capability flags, and `MTPOverlayClusterIdentity`.
- `receipt.json`: original MTP SHA-256 as source digest plus SHA-256 for `payloads/mtp.bin` and `capabilities.json`.
- `payloads/mtp.bin`: original BF16 tensor byte ranges, sorted by tensor name, with the existing 16 KiB placement alignment.
- `capabilities.json`: `present_packed`, `phaseAUsesMTP=false`, `phaseB2Ready=false`.

The overlay identity contains the complete base `ClusterIdentity`, including all four base package digests, the original MTP digest, and four overlay package digests. Overlay package digests authenticate rank, node, base identity, MTP identity, capabilities, placements, and receipt. Sorted node/digest entries make manifests byte-identical across independent builds.

Strict verification loads and validates the entire base cluster, requires a uniform MTP-free base with matching source digest, then requires four distinct overlay ranks bound to that exact identity. It rejects missing or duplicate ranks, missing or duplicate tensors, non-MTP placements, wrong base identities, unexpected receipt paths, symlinked files, and any payload/metadata hash mismatch. Receipts contain no base payload paths.

## Placement policy

The overlay deliberately preserves the reviewed initial MTP correctness policy: each whole tensor is resident on every rank, with rank 0 as authoritative owner and ranks 1–3 as physical replicas. The current draft tensor adapter reads whole tensors; partial attention or expert slicing is not claimed before distributed draft execution defines and verifies that layout. Thus the overlay removes the approximately 44.78 GB base duplication per node, while retaining the BF16 MTP replication cost and alignment padding.

## Build and verify

From the repository root after `swift build -c release --product ttdd`:

```sh
.build/release/ttdd pack-mtp-overlay \
  --base-packages models/qwen38-flash-next-hybrid \
  --mtp models/qwen3.8-flash-next_mtp/mtp.safetensors \
  --output models/qwen3.8-flash-next-v3-mtp1-overlay

.build/release/ttdd verify-mtp-overlay \
  --base-packages models/qwen38-flash-next-hybrid \
  --output models/qwen3.8-flash-next-v3-mtp1-overlay
```

The pack command refuses existing node outputs, verifies the original MTP SHA-256 `fc2df58dee2bfa2d7e3e73c0f0b2b7ef403501d4441886d5bb7c82f1b73f623b`, streams source ranges in bounded chunks, strictly verifies staged and published packages, and prints exact per-node byte totals. Verify repeats base and overlay validation without modifying either input.

## Verification and remaining gate

Synthetic tests prove canonical independent rebuilds, no base payload entries, exact original-byte round trips for all 31 tensors, whole-tensor four-rank ownership/replicas, and all strict rejection classes above. Existing Packer regressions remain green.

Real publication and independent strict verification passed at `models/qwen3.8-flash-next-v3-mtp1-overlay/` (gitignored). Every node contains exactly 5,214,437,376 payload bytes and 9,973 manifest/receipt/capability bytes:

| Node | Exact total bytes | GiB |
| --- | ---: | ---: |
| node1 | 5,214,447,349 | 4.855624 |
| node2 | 5,214,447,349 | 4.855624 |
| node3 | 5,214,447,349 | 4.855624 |
| node4 | 5,214,447,349 | 4.855624 |

A separate range-by-range comparison confirmed all 31 original BF16 names, shapes, and payload bytes on every node. The original MTP SHA-256 remains unchanged. No original MTP, derived SSDAI, or existing full package was deleted.

Draft execution, K=1 correctness, K=2–3 lossless acceptance, distributed slicing, and throughput qualification are not implemented or claimed. `phaseB2Ready` must remain false until those execution gates pass.
