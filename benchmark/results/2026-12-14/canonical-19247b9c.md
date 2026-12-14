# Canonical prompt benchmark — 2026-12-14

## Configuration

- **Prompt:** `difference swift vs c++ in detail in 10 chapters` (exact string)
- **Endpoint:** `POST /v1/chat/completions`, `stream: true`, `stream_options.include_usage: true`
- **Model:** `qwen3.8-flash-next-hybrid`
- **Max tokens:** 512
- **Serving binary:** `~/Downloads/TTDD/bin/ttdd`
- **Binary SHA-256:** `1444388fa57fe556809f578dfd2e00864994a9a377622a5b5adcae5d4121fa52`
- **Build commit:** `19247b9c1959526a945a50f4e7db0992218ca86b` (built on node1 via `tools/build_m2_release.py`, deployed identically to node1–node4)
- **Cache:** `serve_ab.sh` budget `--cache-capacity 3400` (resolved L1 cap 3,140 + L2 mmap 760)
- **Nodes:** node1–node4, raw Thunderbolt L2 ring

## Result (streaming run)

| Metric | Value |
| --- | ---: |
| Prompt tokens (server, ChatML) | **64** |
| Client TTFT | **5,431.04 ms** |
| Response headers | 54.06 ms |
| Server prefill | **5,369.18 ms** |
| Decode throughput (ITL) | **10.85 tok/s** |
| Decode interval | 92.19 ms/tok |
| Completion tokens | **512** |
| Client wall | 52,542.74 ms |
| `ane_pf` | 0 |

Server telemetry:

```text
[TP4-TTFT rank=0] prompt_tok=64 prefill_ms=5369.18 ane_pf=0
[TP4-FAST rank=0] wall=92.19 ms/tok (10.85 tok/s) hits=206894/245280 l2=13349/13357(ins=38381) pf=26506/55453(-1179) ane=0 sync=sharedEvent:85453(to=4) ...
```

After-run swap:

- node1: 53.06 MiB used
- node2: 0.25 MiB used
- node3: 0.00 MiB
- node4: 0.00 MiB

## Notes

The 512-token cap was reached. A companion non-stream 512-token request returned
`reasoning_content` (2,168 characters) and an empty `content` field, so this
record is a timing qualification, not a complete 10-chapter answer. The
benchmark ran with ANE prefill inactive (`ane_pf=0`); the prefill path is the
current serving default (Metal).

Evidence logs remain on node1 under
`~/Downloads/TTDD/benchmark-results/canonical-19247b9c-stream-rank0.log` and the
corresponding rank logs on the other nodes.
