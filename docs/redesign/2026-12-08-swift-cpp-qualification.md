# TTDD Swift/C++ prompt and timing qualification — 2026-12-08

## Configuration

Prompt: `difference swift vs c++ in detail in 10 chapters'` using the installed
`qwen3.8-flash-next-hybrid` model. Production inference used the C99 raw-L2
TB4Net transport with LZMESH explicitly unset. The node1-built release executable
has SHA-256 `2e81562ed3b1bc6ca31853710c78bf66a0b87a744759e864da9db26e8d3461e3`.

`TB4NetC` now receives explicit `-O2`; its release compiler response file contains
`-Os ... -O2`, so `-O2` is the effective final optimization flag.

## Failure and fix

A long generation initially returned a generic `generation failed`. Root logging
identified `nonMonotonicDetokenization`: an incomplete UTF-8 sequence emitted
`` before the next token completed it as `❌`. The incremental detokenizer now
withholds trailing replacement characters and performs a canonical final flush.
The observed token sequence is a node-side regression and passes, as does the
existing incremental-delta test. Root cluster failures and the HTTP listening
marker are now flushed to logs.

Two unrelated failures remain in the broader serving suite: context validation
returns `invalidRequest` where `payloadTooLarge` is expected, and a control
reordering/oversize test does not throw. They predate and do not cover this
Unicode fix; neither is presented as passing.

## Measured results

### Full generation

The 4,096-token request completed with `finishReason=length`, no detokenization
failure, and no TB4Net error. It produced seven chapter headings at the token
limit. Response text is retained on node1 under
`benchmark-results/swift-cpp-complete-20261208-044329-response.txt` and copied to
the MacBook's `.runtime/verify-tb4net-reliability/` directory.

### Audited 128-token timing run

- Client-measured TTFT: **2.181 s**.
- Root server prefill wall time: **2.158 s** (13 prompt tokens).
- Decode: **9.87 tok/s on every rank** (101.31–101.32 ms/token).
- No LZMESH, ANE prefill, transport error, or serving error was logged.

### 512 MiB additional cache

The budget was increased from 2,880 to **3,392** slots. The dual-stride allocator
resolved this to 4,070 slots from 3,456. On the same 128-token request:

- Client TTFT: **2.280 s**.
- Root prefill: **2.260 s**.
- Decode: **10.58 tok/s on every rank** (94.51 ms/token), **+7.2%** over the
  matched 9.87 tok/s run.
- No new swap on any node. Node1 remained at its pre-existing 73.44 MiB residual
  from the earlier debug run; nodes2–4 remained at zero. The fixed 2,880-slot
  release also measured 0.00 MiB new swap before the increase.

This is a measured result for this prompt and 128-token window, not a new global
model-performance claim or an implicit change of every CLI default.

## TB4Net verdict

Both final generation logs and all rank logs are free of cluster failures,
TB4IO failures, and timeout messages. The earlier ring matrix, 100/100 duplex,
70/70 fresh-start, and C 1 GiB stream gates remain the transport qualification.
The detokenization failure was not a TB4Net fault.
