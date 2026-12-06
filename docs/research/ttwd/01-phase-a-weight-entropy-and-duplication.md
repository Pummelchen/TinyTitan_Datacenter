# Phase A — Real Model Weight Entropy, Duplication & Similarity Analysis

**Analyzer:** [ttwd_phase_a_analyzer.cpp](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_phase_a_analyzer.cpp)  
**Raw Data:** [phase_a_full.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_a_full.json), [phase_a_pattern_duplication.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_a_pattern_duplication.csv)  
**Scope:** Complete 4-rank production `routed_experts.bin` packages (`98,304` slices, `1,887,436,800` group-64 tiles, `120,795,955,200` quantized weights, `68,451,041,280` aligned bytes).

---

## 1. A1 — Quantized Weight Distribution & Theoretical Ceiling

### 1.1 Global 4-Bit Code Histogram (`120.80B` Weights)

Because each group of 64 weights is affine-quantized (`w = code * scale + bias`, where `bias ≈ min(w)` and `scale ≈ (max(w) - min(w)) / 15`), the 16 codes map the local `[min, max]` interval of a roughly Gaussian 64-element slice. Consequently, central codes (`7` and `8`) peak near `11.8%` while extreme clipping/outlier endpoints (`0` and `15`) show slight boundary accumulation (`2.16%` vs `1.84%` at `1` and `14`):

| Code | Count | Probability | Ideal `-log2(p)` Bits | Code | Count | Probability | Ideal `-log2(p)` Bits |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `2,614,322,335` | `2.1642%` | `5.530` | `8` | `14,264,695,243` | `11.8089%` | `3.082` |
| `1` | `2,226,560,320` | `1.8432%` | `5.762` | `9` | `12,929,223,830` | `10.7034%` | `3.224` |
| `2` | `3,707,132,725` | `3.0689%` | `5.026` | `10` | `10,786,079,389` | `8.9292%` | `3.485` |
| `3` | `5,707,596,673` | `4.7250%` | `4.404` | `11` | `8,162,053,358` | `6.7569%` | `3.887` |
| `4` | `8,198,110,282` | `6.7867%` | `3.881` | `12` | `5,730,933,126` | `4.7443%` | `4.398` |
| `5` | `10,738,748,112` | `8.8900%` | `3.492` | `13` | `3,691,970,637` | `3.0564%` | `5.032` |
| `6` | `12,989,574,428` | `10.7533%` | `3.217` | `14` | `2,234,867,860` | `1.8501%` | `5.756` |
| `7` | `14,202,273,126` | `11.7572%` | `3.088` | `15` | `2,611,813,756` | `2.1622%` | `5.531` |

### 1.2 Invariance Across Layers, Experts, Projections & Positions

| Dimension | Measured Entropy (`bpw`) | Interpretation |
|---|---:|---|
| **Global i.i.d. Q4 code entropy $H(W)$** | **`3.742503 bpw`** | `93.56%` of maximum 4-bit uniform entropy (`4.0000 bpw`); saves at most `0.2575 bpw` (`6.44%` of Q4 bytes). |
| **Within-group conditional entropy $H(W_{i+1} \mid W_i)$** | **`3.737306 bpw`** | Neighboring weights share only **`0.005197 bits`** of mutual information; weights inside a group are nearly independent. |
| **Cross-group conditional entropy $H(W_{g+1,0} \mid W_{g,63})$** | **`3.737227 bpw`** | Practically identical (`0.005276 bits` MI); no structural boundary repetition across groups. |
| **By Projection (`gate` / `up` / `down`)** | `3.7400` / `3.7410` / `3.7464 bpw` | All three projections differ by `< 0.0064 bpw` (`< 0.17%`); per-projection code tables buy nothing. |
| **Across all 48 Layers (`L0`..`L47`)** | `3.7196 bpw` (`L0`) – `3.7463 bpw` (`L21`) | Extremely tight `0.0267 bpw` span across the entire 48-layer depth. |
| **Across all 24,576 Experts** | Mean `3.7425` ± `0.0058 bpw` (`[3.6844, 3.7542]`) | Different experts do **not** have distinct statistical distributions ($\sigma = 0.0058$ bits). |
| **Across Positions `0..63` inside Group** | `[3.7369, 3.7483] bpw` | Uniform across lanes. (Empirical 64-sample single-group plug-in entropy averages `3.4606 bpw` purely due to finite-sample Miller–Madow bias $-\frac{15}{2 \ln 2 \cdot 64} \approx -0.17\text{ bpw}$, which requires per-group overhead exceeding any gain if coded individually.) |

### 1.3 Mathematical Lossless Compression Ceiling (Including Metadata & Alignment)

- **Disk-aligned TTDD baseline:** `68,451,041,280 B / 120,795,955,200 weights` = **`4.533333 bpw`** (`0.7353%` is trailing 16 KiB zero-padding: `4,096 B` on 544 KiB slices, `6,144 B` on 816 KiB slices).
- **Unpadded 36-byte tile baseline:** `36 × 8 / 64` = **`4.500000 bpw`** (`4.0000 bpw` codes + `0.5000 bpw` BF16 scale/bias).
- **Joint `(scale, bias)` metadata entropy:** `13.613409 bits / 64 weights` = **`0.212710 bpw`** (independent sum: `(6.8826 + 7.3575) / 64 = 0.222501 bpw`).
- **Strict Lossless Information Floor (Markov-1 codes + Joint scale/bias):**
  $$H_{\text{min}} = 3.737306 + 0.212710 = \mathbf{3.950016\text{ bpw}}$$
- **Maximum Theoretical Lossless Savings vs. Production 16 KiB-Aligned Records:**
  $$1 - \frac{3.950016}{4.533333} = \mathbf{12.867\%}\quad (\text{Compression Ratio Ceiling} = \mathbf{1.1477\times})$$

---

## 2. A2 — Exact Pattern Duplication Analysis

The analyzer evaluated exact weight-sequence granularities from `2` to `256` weights and byte-aligned chunks from `256 B` to `16 KiB`, strictly distinguishing **gross duplicate coverage** from **net serialized storage savings** (including dictionary RAM/serialization and 1-bit escape + reference width):

| Granularity | Block Bytes | Total Blocks | Unique Patterns | Gross Dup Coverage (`count ≥ 2`) | Redundant Copies | Best Escaped Dict Entries (RAM) | Net Serialized Savings | Serialized Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `2 weights` | `1 B` | `60.40B` | `256` (exact) | `100.00%` | `100.00%` | `64` (`64 B`) | **`+2.24%`** | `1.0229×` |
| `4 weights` | `2 B` | `30.20B` | `65,536` (exact) | `100.00%` | `99.9998%` | `8,192` (`16 KiB`) | **`+3.76%`** | `1.0391×` |
| `8 weights` | `4 B` | `550.50M` (rep) | `~362.46M` | `2.17%` | `1.69%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `16 weights` | `8 B` | `275.25M` (rep) | `~275.07M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `32 weights` | `16 B` | `137.63M` (rep) | `~137.63M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `64w raw Q4 tile` | `32 B` | `678.30M` | `~678.30M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `64w full Q4 tile` | `36 B` | `678.30M` | `~678.30M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `128 weights` | `64 B` | `34.41M` (rep) | `~34.41M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `256 weights` | `128 B` | `17.20M` (rep) | `~17.20M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `Chunk 256 B` | `256 B` | `95.39M` | `~95.39M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `Chunk 1 KiB` | `1,024 B` | `23.85M` | `~23.85M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `Chunk 4 KiB` | `4,096 B` | `16.56M` (all) | `~16.56M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |
| `Chunk 16 KiB` | `16,384 B` | `4.08M` (all) | `~4.08M` | `0.0000%` | `0.0000%` | `0` (`0 B`) | **`0.00%`** | `1.0000×` |

**Why macro-duplication vanishes above 4 weights:** At `3.7425 bpw`, an `N`-weight block carries `3.7425 × N` bits of entropy:
- At `N = 8` (`4 B`), block entropy is `29.9 bits` (~`1.04 billion` effective states), so collisions in `550M` samples are birthday-paradox noise (`2.17%` gross, `0.00%` net after adding a 1-bit escape flag).
- At `N = 64` (`32 B` raw Q4 tile), block entropy is **`239.5 bits`** ($2^{239.5} \approx 1.1 \times 10^{72}$ states). Across all `1.89 billion` tiles in the 125B model, the probability of **even a single genuine duplicate 64-weight tile** is $\approx 10^{-54}$. Content-addressed block deduplication of Q4 tiles saves literally **zero bytes**.
- At `N = 4` (`2 B`), `100%` gross duplication is trivial pigeonhole repetition ($30.2\text{B}$ occurrences over $2^{16} = 65,536$ possible `uint16` values), and a fixed-width `8,192`-entry (`13`-bit + `1`-bit escape = `14` bits vs `16` bits) dictionary captures only **`3.76%`** of raw Q4 bytes—strictly inferior to variable-length entropy coding (`rANS`, which captures `6.44%` without escape bit waste).

---

## 3. A3 — BF16 Scale and Bias Deduplication

Across all `1,887,436,800` tiles (`7.55 GB` of metadata across the 4 nodes):

| Metric | Scale (`BF16`) | Bias (`BF16`) | Combined Metadata |
|---|---:|---:|---:|
| **Raw size** | `2.00 B/tile` (`16 bits`) | `2.00 B/tile` (`16 bits`) | `4.00 B/tile` (`7.55 GB`) |
| **Unique global values** | **`863`** (of `65,536`) | **`944`** (of `65,536`) | `~157,865` unique `(scale, bias)` pairs |
| **Average unique values per layer** | `591` | `701` | — |
| **Global Shannon entropy** | **`6.8826 bits`** | **`7.3575 bits`** | `14.2401 bits` indep / **`13.6134 bits` joint** |
| **Per-layer Shannon entropy** | `6.8633 bits` | `7.3471 bits` | Layer-specific tables save `< 0.03 bits/tile` |
| **Adjacent-group delta (`u16`) entropy** | `7.3049 bits` | `7.8150 bits` | Worse than direct coding (`+0.42` to `+0.46 bits`) |
| **10-bit Indexed Palette Compression** | `10 bits/tile` + `1.7 KiB` table | `10 bits/tile` + `1.9 KiB` table | **`37.50%` metadata savings** (`4.72 GB`) |
| **Separate Entropy-Coded Streams** | `~6.88 bits/tile` | `~7.36 bits/tile` | **`55.50%` metadata savings** (`6.12%` of full expert!) |

**Key Structural Finding:** Separating packed Q4 weights from quantization metadata (and splitting BF16 into high exponent/sign bytes vs. low mantissa bytes) is **essential** for conventional codecs: in the inline 36-byte tile layout, BF16 exponents sit `36` bytes apart (breaking byte-level Huffman/FSE clustering in LZ4 and ZSTD). Transposing `[q4 | scale_hi | scale_lo | bias_hi | bias_lo]` boosts ZSTD Level 3 compression from `6.85%` to **`10.90%`**!

---

## 4. A4 — Cross-Expert Similarity

Evaluating `128` real `192`-channel expert slices (`737,280 B` Q4 codes + `92,160 B` scales/biases = `829,440 B` each) against all `127` same-coordinate peers within the same layer (and across layers `L0` vs `L15`):

- **Exact positional nibble match (best peer out of 127):** Mean **`8.59%`** (max **`9.11%`**), barely above uniform random chance (`6.25%`) and matching the inner product $\sum_{c=0}^{15} p_c^2 \approx 8.51\%$ of two **completely independent** draws from the marginal Q4 distribution!
- **Cross-layer best nibble match (`L0` vs `L15`):** **`8.56%`**—confirming that within-layer experts are no more correlated in quantized code space than experts from unrelated layers.
- **Bitwise Hamming distance (best peer):** Mean **`49.93%`** (min `49.90%`, cross-layer `49.94%`)—indistinguishable from coin-flip `50.00%`.
- **Exact `32 B` tile matches against best peer:** **`0` out of `2,949,120`** tile comparisons.
- **XOR difference entropy:** **`3.9333 bpw`** (worse than raw `3.7425 bpw`!), yielding `817,140 B` vs `829,440 B` raw (`1.48%` logical savings, `0.02%` after 16 KiB alignment).
- **Sparse difference mask encoding (`1`-bit mask + `4`-bit non-zero nibbles + scales/biases):** Mean **`950,448 B`** (`+13.7%` larger than the `835,584 B` aligned slice).
- **Double-Read SSD Hazard:** If the reference expert is not permanently pinned in RAM, an SSD miss on the target expert triggers a second SSD read when the reference expert is evicted—reading `>1.6 MiB` instead of `0.8 MiB` and doubling NVMe queue contention.
