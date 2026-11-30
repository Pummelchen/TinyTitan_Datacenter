# BF16 MTP source integration and V3 package report — 2026-11-30

## Result

**Source integration and four-package packing: PASS.** The separate BF16 MTP artifact was integrated into a new verified SSDAI clone and four new V3 packages. No nodes were accessed, no inference ran, and neither original input changed.

## Inputs preserved

- Base: `models/qwen3.8-flash-next_125B_A6B_4E-8R-16N`
- Base manifest SHA-256 after integration: `061fbb54ee96024265a5aa820b08add10ff3e0f1281c861ef77258cd7cb5828b` — unchanged.
- Original MTP: `models/qwen3.8-flash-next_mtp/mtp.safetensors`
- Original MTP SHA-256 after integration: `fc2df58dee2bfa2d7e3e73c0f0b2b7ef403501d4441886d5bb7c82f1b73f623b` — unchanged.
- All 31 MTP tensors remain BF16 with original names, shapes, and bytes. No 8-bit conversion was performed.

## Implementation and verification

- `07e389c8` — atomic BF16 source integration.
- `a35f9cd2` — overflow/short-read evidence and complete file-size preservation.
- `8a9443c8` — bounded 4 MiB reads/writes for large BF16 tensors.
- Full serial suite: **95 tests, 0 failures, zero warnings**.
- Independent scoped reviews passed conversion, evidence, and large-I/O fixes.

The real pack initially failed with `readFailed("model_weights.bin", EINVAL)` after routed/shared packing. Root cause was the 3,355,443,200-byte 3D BF16 `gate_up_proj` causing oversized `pread`/`write` requests. The fix caps requests at 4 MiB, advances by actual positive counts, retries EINTR, and preserves exact hashes. Failed staging data was removed before the restarted pack; no final package was published by the failed attempt.

## Derived source

- Path: `models/qwen3.8-flash-next_125B_A6B_4E-8R-16N-mtp1-bf16`
- Model ID: `qwen3.8-flash-next-8bitrest-mtp1-bf16`
- Resident tensors: **1,110 = 1,079 base + 31 MTP**
- `model_weights.bin`: 10,473,792,256 bytes
- `model_weights.bin` SHA-256: `26028f281a2b178711a87cbd69b4c12fe33731529f3b8adf6bc8cf660dc716c5`
- Conversion wall time including release build and verification: **779.015 s**
- Post-publication source verification and all input/original-byte comparisons passed.

## Four MTP-bearing V3 packages

Output: `models/qwen3.8-flash-next-v3-mtp1-bf16/node1` through `node4` (gitignored).

| Node | Total bytes | Total GiB |
| --- | ---: | ---: |
| node1 | 49,999,331,396 | 46.565506 |
| node2 | 49,999,454,695 | 46.565621 |
| node3 | 49,999,494,111 | 46.565658 |
| node4 | 49,999,609,927 | 46.565765 |

Every package has:

- **45,225 placements**, including 24,576 routed, 48 shared, and **31 MTP** placements.
- A common cluster identity with model ID `qwen3.8-flash-next-8bitrest-mtp1-bf16`.
- Five SHA-256 receipt entries and strict cluster/post-publication verification.
- `mtpStatus = present_packed`, `phaseAUsesMTP = false`, `phaseB2Ready = false`.

The restarted pack completed with exit code 0 after `strictVerification 4/4` and `postPublicationVerification 4/4`. Its wall time including release build and verification was **1,128.102 s**. No staging directories remain.

Raw BF16 MTP is currently replicated on each rank by the reviewed placement path, accounting for the roughly 4.856 GiB/node increase before alignment. This is the selected initial correctness policy, not an optimized storage layout.

## Remaining gates

1. M2-3/Task 3 remains the next main-model gate: TTDD unsharded FP16 reference and separate KV8 qualification at 32K.
2. MTP execution is not implemented. Implement official draft dataflow and separate draft state, starting at K=1 before K=2–3.
3. `phaseB2Ready` remains false until execution, numerical correctness, and acceptance tests pass. No MTP throughput is claimed.
4. Node access and distribution remain blocked until the user explicitly ends maintenance mode.
