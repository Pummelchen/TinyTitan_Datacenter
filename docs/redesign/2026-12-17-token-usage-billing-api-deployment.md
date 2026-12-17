# Token usage/billing API deployment and live verification (2026-12-17)

## Deployed state

All four nodes now run the `ttdd` release built from source commit
`db64ca7d3be8b03953d61c583229ed976f69fbd0`:

| Item | Value |
|---|---|
| Source commit | `db64ca7d` (`test(anthropic): cover background compaction swap`) |
| Deployed binary SHA-256 | `ea5c7edaef8855a09ef41953dcbbb0c0ffae9b61bd00681f30c737dee2811e56` |
| Binary size | 20,223,352 bytes |
| Build receipt SHA-256 | `954f177a458e4caf90b4d30e9ccd08f3543dce401edd69089b65f70ee6815d0a` |
| Build log SHA-256 | `9b6c0814f61db4601c280f5d71337ceb8f82822badfddf1580c59b934bf21937` |
| Rollback copy | `~/Downloads/TTDD/bin/ttdd-prev`, SHA-256 `57cf7cfde1dd4bfce424c812b638bfb0642d3d39ff13092303b9d7e92ca35373` (`81cb7dd0`) on all four nodes |

The release was built on node1 from a clean shallow clone of
`audit/2026-12-14` checked out as local `main`, using
`tools/build_m2_release.py` with Swift 6.4.2 and the normal release flags
(`-O`, `-target-cpu apple-m2`, warnings-as-errors, and `-O2` for C/C++/TB4NetC).
The rebuilt command had 72 Swift and 31 C compiler invocations.

The new binary and receipt were copied to all four nodes and activated by
stopping all four ranks together; the pre-GUI supervisors then relaunched them
together on the new binary. `/ready` returned HTTP 200 after the restart. The
`db64ca7d` build includes the non-terminal Anthropic tool-use breakpoint change
and the background-compaction client-swap test.

## Live verification

The first attempted deployment (`d74a6609`, binary SHA
`7bd7fa661a1e708bca1717535e2efdf47c0ba691c8f2a1074d3d173fd787b349`) exposed a
prompt-cache segmentation bug during the first cache-enabled live request:
TTDD split prefix prefill at a breakpoint, and each segment's last token was
treated as a final prefill token. A segment ending on a stopping token could
therefore finish the runner before the remaining prefix was fed; the request
failed with `runFinished` and the cluster became not ready. The broken binary
was replaced with `28b8995f`, which adds a `finalizesLastToken` flag to
`DistributedModelRunner.prefill`; prefix-cache segments pass `false`, and only
the final prompt token can finish the runner. A regression test covers a
non-final segment whose output is a stop token.

After the fixed deployment:

- `GET /health` returned `{"status":"ok"}` and `GET /ready` returned
  `{"model":"qwen3.8-flash-next","status":"ready"}`.
- A short thinking-off Chat request returned HTTP 200 with content `OK` and
  usage `prompt_tokens=17`, `completion_tokens=2`.
- A two-request cache test sent an identical 132-token Chat prompt with an
  explicit `prompt_cache_options` and `prompt_cache_breakpoint`:
  - Request 1: HTTP 200, 9.09 s, `prompt_tokens=132`,
    `completion_tokens=8`, `cached_tokens=0`, `cache_write_tokens=131`.
  - Request 2: HTTP 200, 0.96 s, `prompt_tokens=132`,
    `completion_tokens=8`, `cached_tokens=131`, `cache_write_tokens=0`.
  This confirms the cache-write on a miss and cache-read on the following hit
  with the same process and prompt.
- `GET /v1/usage` returned the three live request records with disjoint
  categories: request 1 had `input_tokens=17`, `output_tokens=2`; request 2
  had `input_tokens=1`, `output_tokens=8`, `cache_write_tokens=131`; request 3
  had `input_tokens=1`, `output_tokens=8`, `cache_read_tokens=131`.
- `GET /v1/usage/{response_id}` returned the record for the cached request,
  and `GET /v1/usage?after=1&limit=2` returned sequences 2 and 3 with
  `has_more=false`.

After the final `db64ca7d` deployment, a thinking-off Chat smoke returned HTTP
200, content `OK`, `prompt_tokens=17`, `completion_tokens=2`; `/v1/usage` showed
one live request record. The binary hash on all four nodes matches the receipt.

## Tests

- `APIFeaturesTests`: 47 tests passed, including background-compaction client swap coverage.
- `QwenCloudGatewayTests`: 20 tests passed.
- `DistributedModelRunnerTests`: 28 tests passed, including the new
  non-final-prefill-segment regression.
- Expanded focused suite on node1: **287 tests passed**, 0 failures.
- SwiftLint clean; release build receipt generated.

The `ttdd-monitor` binary was not rebuilt or redeployed. It remains v44.
