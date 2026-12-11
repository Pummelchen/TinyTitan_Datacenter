# Phase B & Phase C — Experimental Compression Formats & Exact Verification Report

**Implementation:** [ttwd_phase_bc_codecs.cpp](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_phase_bc_codecs.cpp)  
**Executed On:** `node1` (`Apple M2`, 8 GB RAM, macOS 27.2.1, under `~/Downloads/TTDD`)  
**Raw Data:** [phase_bc_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_bc_node1.json), [phase_b_compression_comparison.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_b_compression_comparison.csv)

---

## 1. Experimental Setup

- **Training Set:** `64` disjoint slices (`L0, L12, L24, L36`, experts `0..15`).
- **Held-Out Evaluation Set:** `128` expert slices spanning 8 layers (`L0, L7, L15, L23, L31, L39, L43, L47`) and all 4 rotated slice geometries (`64 × 192`-channel `816 KiB` + `64 × 128`-channel `544 KiB` = `89,128,960 B` aligned / `88,473,600 B` unpadded).
- **Physical Alignment Accounting:** Every format is evaluated across three byte metrics:
  1. **Logical compressed bytes** (serialized stream + headers + checksums).
  2. **4 KiB-aligned SSD bytes** (`ceil(len / 4096) * 4096`).
  3. **16 KiB-aligned SSD bytes** (`ceil(len / 16384) * 16384`, matching macOS Apple Silicon VM page size and `F_NOCACHE` / `MTLIOCommandQueue` transfer alignment).

---

## 2. Phase B Complete Compression Comparison (`24` Variants)

| Format ID | Category | Dict/Base RAM | Logical Bytes | Logical Savings | 4K-SSD Savings | 16K-SSD Savings | Ratio | Decode (`ms/slice`) | Exact SHA-256 |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `B1_TTDD_Q4_Aligned_Baseline` | B1 Baseline | `0 B` | `89,128,960` | `0.00%` | `0.00%` | **`0.00%`** | `1.000×` | `0.000` | PASS |
| `B1b_TTDD_Q4_Unpadded_StripZeroPad` | B1 Baseline | `0 B` | `88,473,600` | `0.74%` | `0.59%` | **`0.00%`** | `1.007×` | `0.010` | PASS |
| `B2_LZ4_Fast` | B2 Conv. | `0 B` | `88,820,729` | `0.35%` | `0.00%` | **`0.00%`** | `1.003×` | `0.024` | PASS |
| `B2_LZ4_HC9` | B2 Conv. | `0 B` | `88,559,176` | `0.64%` | `0.29%` | **`0.00%`** | `1.006×` | `0.050` | PASS |
| `B2_Apple_LZFSE` | B2 Conv. | `0 B` | `83,571,527` | `6.24%` | `5.95%` | **`5.88%`** | `1.066×` | `0.847` | PASS |
| `B2_ZSTD_L1` | B2 Conv. | `0 B` | `82,990,898` | `6.89%` | `6.59%` | **`5.88%`** | `1.074×` | `0.506` | PASS |
| `B2_ZSTD_L3` | B2 Conv. | `0 B` | `83,019,724` | `6.85%` | `6.57%` | **`5.88%`** | `1.074×` | `0.505` | PASS |
| `B2_ZSTD_L9` | B2 Conv. | `0 B` | `82,990,815` | `6.89%` | `6.59%` | **`5.88%`** | `1.074×` | `0.504` | PASS |
| `B2_ZSTD_L19` | B2 Conv. | `0 B` | `82,704,474` | `7.21%` | `6.87%` | **`5.88%`** | `1.078×` | `0.579` | PASS |
| `B2_ZSTD_TrainedDict_1MiB` | B2 Conv.+Dict | `1.00 MiB` | `83,006,243` | `6.87%` | `6.58%` | **`5.88%`** | `1.074×` | `0.595` | PASS |
| **`B2_ZSTD_L3_SeparatedStreams`** | **B2 Conv.+Sep** | **`0 B`** | **`79,410,147`** | **`10.90%`** | **`10.64%`** | **`9.43%`** | **`1.122×`** | **`0.521`** | **PASS** |
| **`B2_Custom_rANS4_SelfContained`** | **B2 rANS** | **`0 B`** | **`78,728,752`** | **`11.67%`** | **`11.26%`** | **`9.74%`** | **`1.132×`** | **`1.690`** | **PASS** |
| `B3_Global_64KiB_2B_4w` | B3 Fixed Dict | `64 KiB` | `88,934,440` | `0.22%` | `0.00%` | **`0.00%`** | `1.002×` | `2.745` | PASS |
| `B3_Global_256KiB_4B_8w` | B3 Fixed Dict | `256 KiB` | `90,904,162` | `-1.99%` | `-2.35%` | **`-3.53%`** | `0.980×` | `0.650` | PASS |
| `B3_Global_1MiB_4B_8w` | B3 Fixed Dict | `1.00 MiB` | `90,881,032` | `-1.97%` | `-2.30%` | **`-3.33%`** | `0.981×` | `0.665` | PASS |
| `B3_Global_4MiB_4B_8w` | B3 Fixed Dict | `4.00 MiB` | `90,888,408` | `-1.97%` | `-2.35%` | **`-3.51%`** | `0.981×` | `0.669` | PASS |
| `B3_Global_16MiB_4B_8w` | B3 Fixed Dict | `16.0 MiB` | `90,895,819` | `-1.98%` | `-2.35%` | **`-3.53%`** | `0.981×` | `0.672` | PASS |
| `B3_Global_64MiB_8B_16w` | B3 Fixed Dict | `64.0 MiB` | `89,703,936` | `-0.65%` | `-0.88%` | **`-2.35%`** | `0.994×` | `0.219` | PASS |
| `B3_Global_16MiB_32B_64w` | B3 Fixed Dict | `16.0 MiB` | `88,782,336` | `0.39%` | `0.00%` | **`0.00%`** | `1.004×` | `0.105` | PASS |
| `B3_PerLayer_3MiB_Total_2B` | B3 Scope | `3.00 MiB` | `88,898,920` | `0.26%` | `0.00%` | **`0.00%`** | `1.003×` | `0.700` | PASS |
| `B3_Hierarchical_1MiB_4B+64KiB_2B` | B3 Scope | `1.06 MiB` | `91,341,918` | `-2.48%` | `-2.91%` | **`-3.53%`** | `0.976×` | `0.900` | PASS |
| `B4_Dict8B_SparseExceptions` | B4 Exceptions | `8 KiB` | `88,474,112` | `0.73%` | `0.29%` | **`0.00%`** | `1.007×` | `1.265` | PASS |
| `B5_DeltaExpert_RAMPinnedBase` | B5 Delta | `56.25 MiB` | `87,615,168` | `1.70%` | `1.48%` | **`0.02%`** | `1.017×` | `1.384` | PASS |
| **`B6_TTWD_Hybrid_Adaptive`** | **B6 Hybrid** | **`25.0 KiB`** | **`78,481,126`** | **`11.95%`** | **`11.78%`** | **`11.75%`** | **`1.136×`** | **`2.349`*** | **PASS** |

*\*Note: Optimizing `B6` from 4-way (`rans4`) to 8-way interleaved rANS (`rans8` in Phase D) cuts single-thread decode time from `2.35 ms` to **`1.38 ms/slice`** (`~0.42 ms/slice` across 4 parallel workers).*

### Key Findings Across Formats B1–B6

1. **LZ-family codecs (`LZ4`, `LZ4-HC`, `ZDICT`) fail on Q4 weights:** `LZ4` achieves `0.35%` logical and `0.00%` 16K-SSD savings because LZ77 searches for repeated multi-byte strings (`≥ 4 B`), which occur with `< 0.15%` probability in 4-bit quantized weights. Even `ZDICT_trainFromBuffer` with a `1 MiB` trained dictionary (`B2_ZSTD_TrainedDict_1MiB`, `6.87%`) adds **zero** compression over dictionary-free `ZSTD_L1` (`6.89%`) because ZSTD's entire gain comes from its FSE/Huffman literal entropy coder, not LZ77 dictionary matches!
2. **Fixed RAM-resident weight dictionaries (`B3`) are dominated across every budget and scope:**
   - At `2 B` (`4 weights`), a `64 KiB` dictionary (`32,768` entries, `15`-bit ref + `1`-bit flag = `16` bits!) achieves a `90.66%` hit rate (`91.38%` per-layer), yet `15 + 1 = 16` bits equals the raw `16`-bit input width while `9.34%` misses pay `1 + 16 = 17` bits—saving `0.00%` after 16 KiB alignment.
   - At `4 B` (`8 weights`) and `8 B` (`16 weights`), hit rates collapse to `0.15%` and `0.00%`, so the `1`-bit escape bitmap expands the record by `+2%` to `+3.5%`.
3. **Dictionary + Sparse Exceptions (`B4`) cannot beat entropy coding:** Even with a K-modes-refined `1,024`-centroid `8 B` dictionary (`10`-bit ref + `16`-bit nibble mask + `4`-bit corrections), blocks qualify (`≤ 9` differing nibbles out of `16`) only `25.20%` of the time, saving `< 4` bits on qualifying blocks and `0.00%` physical 16K-SSD bytes after record adaptive fallback.
4. **Adaptive Hybrid (`B6_TTWD_Hybrid_Adaptive`) selects entropy coding 100% of the time (`[0 / 128 / 0 / 0]`):** Given free choice per substream among `{Raw, Shared-rANS, ZSTD-L3, Fixed-Dict}`, `B6` selected `Shared-rANS` on `128/128` Q4 weight streams and never selected `Fixed-Dict` once—empirically proving that static order-0 entropy coding over separated streams strictly dominates pattern dictionaries.

---

## 3. Phase C — Mandatory Correctness & Integrity Gates

Every mandatory gate specified in Section 6 passed on real model data (`node1`):

| Mandatory Phase C Gate | Verification Method | Measured Result |
|---|---|---|
| **Byte-for-byte packed Q4 weights** | `memcmp` across all `128` held-out slices (all 24 codecs) + all `24,576` `node1` experts (`B6`) | **`100%` exact (`0` byte mismatches)** |
| **Byte-for-byte BF16 scales & biases** | Verified every reconstructed `36 B` inline tile (`[32..36)`) + trailing 16 KiB zero alignment | **`100%` exact (`0` bit flips, `0` NaN/subnormal drift)** |
| **SHA-256 record verification** | `CC_SHA256` before compression vs after decompression on every slice | **`24,576 / 24,576` exact SHA-256 matches** |
| **All 4 expert slice layouts** | Tested across all 4 `(layer + expert) % 4` rotations (`192/192/128/128` channels) | **`PASS`** (`557,056 B` and `835,584 B` exact) |
| **Random-access reconstruction** | `256` pseudo-random out-of-order slice decodes (`idx = (step*73 + 19) % 128`) | **`256 / 256 PASS`** (zero inter-expert state dependency) |
| **Bounds checking & corrupted-input rejection** | `224` adversarial fault-injection trials (0B/10B/43B/half/len-1 truncations, undersized output buffers, single-bit flips in magic, header, lengths, checksum, and rANS payload) | **`224 / 224` rejected (`100%` fail-closed)** |
| **Deterministic encoding & reconstruction** | Repeated independent `encode_expert()` calls compared bit-for-bit | **`128 / 128` bit-identical compressed streams** |
| **Complete real package conversion** | Full streaming conversion + reconstruction of `node1/payloads/routed_experts.bin` (`17,112,760,320 B`) | **`24,576 / 24,576` verified in `768.53 s`** (`15.07 GB` logical, `15.10 GB` 16K-aligned = **`11.752%` physical savings**) |
