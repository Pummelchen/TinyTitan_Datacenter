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
