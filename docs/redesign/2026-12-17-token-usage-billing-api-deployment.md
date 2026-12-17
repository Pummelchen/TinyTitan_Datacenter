# Token usage/billing API deployment and live verification (2026-12-17)

## Deployed state

All four nodes now run the `ttdd` release built from source commit
`a9ec2f6b2b6d3a8d41f7b0d66d172b8aa51b462d`:

| Item | Value |
|---|---|
| Source commit | `a9ec2f6b` (`fix(cache): inherit request TTL for breakpoints`) |
| Deployed binary SHA-256 | `3829f5492ccad301e535af804097282e30e6713aaa143aeb39876a923ad8f1c3` |
| Binary size | 20,223,352 bytes |
| Build receipt SHA-256 | `66ce89bd008d72f4b2380ebddfad1d82e34b2cc5fe7039043d4a05d817fb2b78` |
| Build log SHA-256 | `7ca6054f14f341ccf485d652f5e7e433ab718dd28a1264311f9ad57438f1a917` |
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

After the `db64ca7d` deployment, a thinking-off Chat smoke returned HTTP 200,
content `OK`, `prompt_tokens=17`, `completion_tokens=2`; `/v1/usage` showed one
live request record.

### Prompt-cache TTL fix (a9ec2f6b)
The deployed `db64ca7d` build used request-level TTL only when breakpoints did
not supply their own default, so an explicit 5-second request TTL was replaced
by the 30-minute breakpoint default. `a9ec2f6b` makes breakpoints without their
own `ttl` inherit the request TTL. After redeploying `3829f549…`:

- an explicit 5-second TTL prompt missed after a 7-second wait
  (`cached_tokens=0`, `cache_write_tokens=96` on both requests);
- a 30-minute TTL prompt hit immediately on the second request
  (`cached_tokens=131`, `cache_write_tokens=0`);
- the binary hash on all four nodes matches the receipt.

## Tests

- `APIFeaturesTests`: 47 tests passed, including background-compaction client swap coverage.
- `QwenCloudGatewayTests`: 20 tests passed.
- `DistributedModelRunnerTests`: 28 tests passed, including the new
  non-final-prefill-segment regression.
- Expanded focused suite on node1: **287 tests passed**, 0 failures.
- SwiftLint clean; release build receipt generated.

The `ttdd-monitor` binary was not rebuilt or redeployed. It remains v44.
