# Mistral 5 Nano — LZMESH weight-compression evaluation

Date: 2026-12-19

## Question

Qwen 3.8 uses an Apple `LZMESH` (`0xE05`) compressed sidecar for routed expert
weights (PlanarZeroScatter, 48×512 entries, 15.94 → 14.44 GiB, −9.42%). Does the
same approach help Mistral 5 Nano's routed MXFP4 expert records?

## Compression measurements

56 actual Mistral expert records (46,792,704 bytes) were compressed with Apple's
Compression framework; all decoded byte-exact.

| Algorithm | Compressed/original | Encode time | Decode time | Decode rate |
|---|---:|---:|---:|---:|
| LZ4 | 1.00013 | 25.7 ms | 0.71 ms | 62.5 GB/s |
| zlib | 0.96698 | 963 ms | 172.9 ms | 0.26 GB/s |
| LZFSE | 0.97325 | 191 ms | 57.0 ms | 0.78 GB/s |
| **LZMESH** | **0.96426** | 49.2 ms | 17.4 ms | **2.57 GB/s** |
| LZRAVEN | 0.96942 | 2,239 ms | 361.8 ms | 0.12 GB/s |

The raw MXFP4 records are nearly incompressible. A Qwen-style 17-byte
plane split (separate the 16 nibble bytes from the E8M0 exponent/scale byte per
17-byte block) improved LZMESH to **0.92073** (7.9% smaller), with decode
4.81 ms for 11.7 MB (~2.43 GB/s), verified byte-exact.

## Why it does not help Mistral decode

- Mistral's per-token routed-expert read traffic is ~223 MiB/node
  (28 blocks × 10 experts × 816 KiB). At ~2.4 GB/s LZMESH decompression, even
  the unique working set (~40 MiB/token) would add ~16 ms/token of CPU work;
  full token-set decompression would be ~90 ms/token.
- Qwen's LZMESH full-decode path already cost 7–8% decode throughput; prefill-only
  avoided the decode penalty but required raw + compressed sidecars (~30 GiB/node).
- Mistral's native records are already packed MXFP4; the Qwen Q4 planar transform
  has more redundancy to exploit. Even the Mistral planar transform only saves
  7.9%, far below the decompression cost.
- Compression of BF16 trunk weights would reduce one-time load/storage, not
  per-token decode I/O; no decode benefit is expected.

## Conclusion

LZMESH should **not** be integrated for Mistral routed experts. Native MXFP4
expert records are high-entropy and decompression is too slow relative to the
saved read bytes. The existing raw pread/page-cache expert path remains best.
