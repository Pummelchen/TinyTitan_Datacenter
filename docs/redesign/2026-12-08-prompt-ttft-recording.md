# Prompt TTFT, prefill, and decode recording — 2026-12-08

## Request

- Prompt: `difference swift and c++ in detail in 10 chapters`
- API: `POST /v1/chat/completions` (ChatML template applied by the server)
- `max_tokens: 512`, `stream: true`, `stream_options.include_usage: true`
- Cache budget `--cache-capacity 3392` → **4,070** dual-stride slots per node
- Four ranks, `serve` on `node1`–`node4`; client on `node1` loopback

## Build and binary attestation

The receipted release was built **on node1** from a clean `--depth 1` clone of
`main`:

| Item | Value |
| --- | --- |
| Commit | `2d0997bc850fecaec8b3a43f8b078ddeb6153cac` |
| Artifact | `bin/ttdd`, sha256 `2f36414bbaa53da53714a7b83b6550cfb2809822018600cbb83003ff20131336` |
| Configuration | `release` |
| Swift flags | `-O -target-cpu apple-m2 -warnings-as-errors` |
| C flags | `-O2 -mcpu=apple-m2` |
| Products | `ttdd`, `ttdd-swift-l2`, `ttdd-swift-saturation` |
| Toolchain | Apple Swift 6.4.2, target `arm64-apple-macosx26.0` |

TB4NetC was checked at the compiler-invocation level: its common-args response
file contains `-Os` followed by **`-O2`** (twice), so `-O2` is the effective
final optimization flag. The receipt’s verifier requires `-O2` and
`-mcpu=apple-m2` on every C invocation.

The same artifact (`2f36414b…`) was deployed to all four nodes as
`bin/ttdd-bench`; every node reported the matching SHA-256.

## Result

| Metric | Value |
| --- | ---: |
| Prompt tokens (server, ChatML) | **64** |
| Client TTFT | **6.157 s** |
| Server prefill | **6.085 s** |
| Prefill throughput | **10.52 tok/s** |
| First token after prefill | ~72 ms |
| Completion tokens | **512** (`finish_reason: length`) |
| Decode window | **52.119 s** |
| Decode throughput (ITL, 511 intervals) | **9.80 tok/s** |
| End-to-end throughput (512 / wall) | **8.79 tok/s** |
| Wall | **58.278 s** |

Server telemetry line:

```text
[TP4-TTFT rank=0] prompt_tok=64 prefill_ms=6085.22 ane_pf=0
```

## Interpretation

TTFT is almost entirely prefill: 6.085 s of the 6.157 s client TTFT. A 64-token
prompt prefills at **10.5 tok/s**, i.e. the same order as decode, so the prefill
path is running effectively token-serial on this configuration. That is the
dominant TTFT cost for short prompts and the reason agent-sized prompts
(7k+ tokens) take minutes. This recording does not change the decode result:
512 tokens decode at 9.80 tok/s.

The completion hit the 512-token cap; this is a timing recording, not a
completeness test of “10 chapters”.

## Reproduction

```bash
# on node1
ssh node1 'cd ~/Downloads/TTDD/build-src && python3 tools/build_m2_release.py'
# deploy bin/ttdd as bin/ttdd-bench on all four nodes (rm before copy)
# on each rank
bin/ttdd-bench serve --rank N --packages models/qwen38-flash-next-hybrid \
  --tokenizer models/qwen38-flash-next-hybrid/tokenizer \
  --host 0.0.0.0 --port 8080 --cache-capacity 3392 \
  --max-context 32768 --timeout 3600
# client (node1 loopback): TTDD_FAST_AUDIT=1 on the ranks for prefill_ms
```

Evidence: `benchmark-results/prompt-20261208/result.json`,
`build-receipt.json`, and `build.log`.

## +300 MiB cache experiment (2026-12-09)

To use ~300 MiB more RAM per node, the budget was raised by 377 slots
(377 × 816 KiB ≈ 300.4 MiB): **3,392 → 3,769**, resolving to **4,523** cache
slots (2,262 narrow + 2,261 wide) versus 4,070 at the baseline. Same prompt,
binary, and four-rank configuration.

| Metric | 3,392 (4,070 slots) | 3,769 (4,523 slots) |
| --- | ---: | ---: |
| TTFT | 6.143 s | 6.083 s |
| Server prefill | 6.075 s | 6.012 s |
| Prefill tok/s | 10.53 | 10.65 |
| Decode tok/s (ITL) | 9.869 | 9.832 |
| End-to-end tok/s | 8.839 | 8.819 |
| Rank-0 footprint | not sampled | **5,129 MB (~5.0 GiB)** |
| Rank-0 swap | 38.6 MB residual | **116.2 MB (+77.6 MB)** |
| node2–4 footprint | — | 5,031–5,034 MB |
| node2–4 swap | 45.6 / 50.8 / 55.8 MB | unchanged |

The extra 300 MiB produces no throughput gain (TTFT improves 60 ms, decode is
0.04 tok/s lower, both within noise) and puts **rank 0 over the 5,120 MiB
budget** with new swap. The 3,392 budget remains the safe ceiling; this
configuration is not adopted.

Evidence: `benchmark-results/prompt-20261208/result-cache3769.json`.

## Promoted BF16 + prefill-only LZMESH default recording (2026-12-13)

Re-recorded cold on the post-audit release binary (`0aae1db610d5fc4cf69efcf8da15cf0be957a4544ad4a2b31422677ddce026c2`, commit `8c96a9b9`) with the current default configuration:

- Canonical prompt: `"difference swift vs c++ in detail in 10 chapters"`
- Package set: `models/qwen38-flash-next-hybrid` (promoted 289-placement BF16 default)
- Expert path: prefill-only LZMESH default (`~/Downloads/TTDD/lzmesh/rankN` + `~/Downloads/TTDD/lzmesh-raw/rankN`)
- Cache budget: `--cache-capacity 3392` (`4,070` dual-stride slots/node)
- Sync: `sharedEvent` default, `0.00M` swap before and after on all four nodes

### 1. Chat completion (`POST /v1/chat/completions`, 512 tokens, cold, model-card defaults)

| Metric | Value |
| --- | ---: |
| Prompt tokens (Qwen 3.8 Jinja template, `effort=xhigh`) | **64** |
| Client TTFT | **5.956 s** (`5,955.6 ms`) |
| Server prefill (`[TP4-TTFT rank=0]`) | **5.885 s** (`5,885.45 ms`) |
| Prefill throughput | **10.87 tok/s** |
| First token after prefill | ~70 ms |
| Completion tokens | **512** (`finish_reason: length`) |
| Client decode window (511 intervals) | **56.444 s** |
| Decode throughput (client ITL / server `[TP4-FAST]`) | **9.05 tok/s** (`110.46 ms/tok`) |
| Median / p95 / p99 ITL | **106.65 / 137.22 / 154.54 ms** |
| End-to-end throughput (`512 / 62.401 s`) | **8.21 tok/s** |
| Cache hit rate (rank 0) | **85.26%** (`209,115 / 245,280`; `22,252 / 37,790` prefetches served) |
| Fast-audit step breakdown (rank 0, ms/tok) | `gdn=28.73` `moeMiss=19.63` `router=14.11` `qsa=13.16` `moeHit=9.78` `moeAR=9.69` `attnAR=8.90` |
| Swap (`node1`–`node4`) | **`0.00M`** |

Compared with the 2026-12-08 pure-Q8 pre-LZMESH recording (`6.157 s` TTFT, `6.085 s` prefill, `9.80 tok/s` decode), TTFT improves by **−201 ms** (prefill-only LZMESH) while decode reflects the previously measured promoted-BF16 dense-dispatch cost (`gdn` ~18.5 → 28.7 ms/tok, `qsa` ~10 → 13.2 ms/tok).

### 2. Raw completion (`POST /v1/completions`, 128 tokens, cold, greedy `temperature: 0`)

- Prompt tokens: **12**
- Server prefill (`[TP4-TTFT rank=0]`): **2.090 s** (`2,089.62 ms`, **5.74 tok/s** cold first-request prefill)
- Server decode (`[TP4-FAST]`, slowest rank): **9.04 tok/s** (`110.64 ms/tok`), cache hits `50,427 / 60,960` (`82.72%`), `0.00M` swap on all four nodes.

Evidence on `node1`: `benchmark-results/prompt-20261213-chat512.json` and `benchmark-results/prompt-20261213-{chat512,raw128}-rank*.log`.

## Promoted BF16 + L2 victim cache + vectorized BF16 kernel recording (2026-12-13, `93dc1f0d`)

Re-recorded on the receipted release binary **`78beea4bb8eff6c007a581d5d9d46474c17b82a5ecd8b78aceaa91420fc30f04`** (build receipt `2474056ee324f5072daa1777fa2357e56283bbc014048686cbdc5c07edbfaba9`, commit `93dc1f0de53df942373701c9a10210ded714d2ab`) deployed across `node1`–`node4`:

- Canonical prompt: `"difference swift vs c++ in detail in 10 chapters"` (`POST /v1/chat/completions`, 64-token ChatML prompt, `max_tokens: 512`, `stream: true`)
- Package set: `models/qwen38-flash-next-hybrid` (all 289 promoted BF16 placements preserved; zero reduction in quantization quality)
- Default serving cache hierarchy: L1 `3,140` budget (`3,768` dual-stride 544/816 KiB `MTLBuffer` slots = `2,502.2 MiB`, keeping `mtl_alloc = 4,341.5 MiB` below M2 IOGPU's `4,360 MiB` residency cliff) + L2 `760` anonymous `mmap` victim/staging slots (`504.4 MiB`), plus prefill-only LZMESH default
- Full architectural & A/B report: [2026-12-13-promoted-bf16-speed-optimizations.md](2026-12-13-promoted-bf16-speed-optimizations.md)

| Metric | `0aae1db6` (`8c96a9b9`) Baseline | `78beea4b` (`93dc1f0d`) Default (with startup prewarm) | `78beea4b` (`93dc1f0d`) Cold (`TTDD_PREWARM_EXPERTS=0`) |
| --- | ---: | ---: | ---: |
| Prompt tokens (ChatML) | **64** | **64** | **64** |
| Client TTFT | `5,955.60 ms` | **`5,371.32 ms`** (`−584.3 ms`) | **`5,551.80 ms`** (`−403.8 ms`) |
| Server prefill (`[TP4-TTFT rank=0]`) | `5,885.45 ms` (`10.87 tok/s`) | **`5,295.29 ms` (`12.09 tok/s`)** | **`5,484.14 ms` (`11.67 tok/s`)** |
| Completion tokens | **512** | **512** | **512** |
| Decode throughput | `9.05 tok/s` (`110.46 ms/tok`) | **`10.37 tok/s` (`96.39 ms/tok`)** | **`10.73 tok/s` (`93.18 ms/tok`)** |
| Step breakdown (`gdn` / `qsa`, ms/tok) | `gdn=28.73` / `qsa=13.16` | `gdn=18.21` / `qsa=7.84` | **`gdn=17.99` / `qsa=7.75`** |
| Greedy output SHA-256 prefix | `abbc855a0de7b617` | **`abbc855a0de7b617`** | **`abbc855a0de7b617`** |
| Cold-boot swap (`node1`–`node4`) | `0.00M` | `0.00M` (`node1`–`node3`; `node4` `23M` only after 3 sequential runs) | **`0.00M` on all 4 nodes** |
