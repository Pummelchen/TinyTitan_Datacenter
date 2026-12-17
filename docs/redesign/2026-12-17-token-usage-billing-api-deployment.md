# Token usage/billing API deployment and live verification (2026-12-17)

## Deployed state

All four nodes now run the `ttdd` release built from source commit
`9c2e7364aba75d86dd73c13a846a4478c2dd30b6`:

| Item | Value |
|---|---|
| Source commit | `9c2e7364` (`fix(metrics): exclude cache-restored tokens from prefill rate`) |
| Deployed binary SHA-256 | `30655dd92c0c7e3df6597ce2bd8b14cc3b3aa02b1971ce2f1f31d7af54b86d67` |
| Binary size | 20,294,184 bytes |
| Build receipt SHA-256 | `a7003abe3f90ca1a1cb2630ce75749b25a6062a1e49edd055bf72e75e3ef3ad2` |
| Build log SHA-256 | `dd027a45a135926cefb3881db79eb7e5ca39af43c3acc7a693198951de17dd02` |
| Rollback copy | `~/Downloads/TTDD/bin/ttdd-prev`, SHA-256 `57cf7cfde1dd4bfce424c812b638bfb0642d3d39ff13092303b9d7e92ca35373` (`81cb7dd0`) on all four nodes |

The release was built on node1 from a clean shallow clone of
`audit/2026-12-14` checked out as local `main`, using
`tools/build_m2_release.py` with Swift 6.4.2 and the normal release flags
(`-O`, `-target-cpu apple-m2`, warnings-as-errors, and `-O2` for C/C++/TB4NetC).
The rebuilt command had 72 Swift and 31 C compiler invocations.

The new binary and receipt were copied to all four nodes and activated by
stopping all four ranks together; the pre-GUI supervisors then relaunched them
together on the new binary. `/ready` returned HTTP 200 after the restart. The
current build includes the cache-aware prefill metric fix and all prior
API/cloud/cache/billing changes.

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

### Default-on cache, per-breakpoint TTLs, and extension (762a1652)
The final build enables the local prompt cache by default (`TTDD_PREFIX_CACHE=0`
disables the default), uses the provider default TTLs (OpenAI 30 minutes,
Anthropic 5 minutes) when no fields are supplied, follows per-breakpoint TTLs,
refreshes an entry's TTL on reuse, and extends a shorter restored prefix by
capturing new longer snapshots. Text breakpoint ends are tokenized as part of
the rendered prefix and rounded to the longest common token prefix.

Live checks after redeploying `ae9ef033…`:

- No cache fields: the 17-token "Reply with exactly OK." prompt wrote 16 tokens
  on request 1 (3.31 s) and read 16 on request 2 (0.26 s).
- Two-suffix extension probe: request A wrote 51 tokens; request B, with a
  different suffix, restored the 40-token breakpoint snapshot, wrote 11 new
  tokens, and took 1.73 s; request C restored all 51 cached tokens and wrote 0
  in 0.42 s. This verifies breakpoint-bounded restore, tokenizer-safe position
  rounding, and cache extension on a partial hit.
- Explicit 5-second TTL: after a 7-second wait, both requests missed and wrote
  96 tokens each. A 30-minute TTL had hit immediately in the preceding build
  test.
- The TTL refresh and expiry path is also covered by
  `DistributedBackendTests/testPrefixCacheTTLRefreshesOnHitAndExpires`.
- `/ready` returned HTTP 200 and the binary hash on all four nodes matches the
  receipt.

### Rolling monthly usage and monitor v46–v56
Rank 0 now appends billable requests to `ttdd-usage.jsonl` and atomically
rewrites `ttdd-usage-monthly.json` under the metrics/run directory every second.
The ledger and `/v1/usage` retain a rolling `365/12`-day window; a background
prune removes records that fall out, and both the records and summary survive a
restart. A request recorded before a full rank restart remained present after
restart (`request_count=1`, `input_tokens=1`, `output_tokens=2`,
`cache_write_tokens=16`) and the summary's `window_days` was
`30.416666666666668`.

`ttdd-monitor` v56 was built with `tools/build_ttdd_monitor.sh`
(SHA-256 `e673e6cd949b1d203122b5a4d0f57ff1ae7b114e6855b4022b47437cddb6f653`).
The old `NODE`/`TRANSPORT`/`HISTORY`/`TB4 MAX`/`SSD MAX` subheader and its rule
were removed, so the four cards move up two lines; their card height remains 15
rows with eleven content rows. Below the cards are two full-width lines for the
rolling `365/12`-day token totals (including cache hit) and the Qwen3.8 Flash
cost. Cost rates per 1M tokens are input $0.150, output $0.470, cache read
$0.016 (implicit and explicit reads share the rate), and cache write $0.200.
`Cache Hit` is cache-read tokens divided by total input tokens.

A synthetic summary at 134×38 rendered
`TOKENS (1 Month)  Total 1.86M  Cache Hit 21%  Input 1.23M  Output 234.57K  Cache Read 345.68K  Cache Write 45.68K`
and `COST (USD)  Total $0.31  Input $0.18  Output $0.11  Cache Read $0.01  Cache Write $0.01`. v48–v53 format all dollar amounts to two decimal places (`$0.00`) and allocate component cents to sum to the total; v50 normalizes the labels to `Cache Hit`, `Cache Read`, and `Cache Write`; v51–v53 align the category columns across both lines and abbreviate large token counts with K/M/B/T/P/E. Live usage after a repeated prompt
reported `cache_read_tokens=16` out of 51 total input tokens, so the monitor
showed `Cache Hit 31%`; the summary's `generated_at` advanced once per second.
No historical per-request usage existed before this deployment, so the rolling
window starts with the first persisted request.

### Cache-aware prefill rate fix (9c2e7364, deployed and live-verified)
The `ttdd` prefill live metric previously reported all prompt tokens as complete
when decoding began, including tokens restored from the prefix cache. A
411-token prompt that restored most of its prefix and prefilled one token could
therefore show over 1500 tok/s in the monitor's Cluster Prefill display.

`9c2e7364` makes the live progress callback report only tokens actually prefilled
after `cachedPrefixLen`; `promptTokens` still records the full prompt, while
`prefillTokens` and the derived rate now count only newly prefilled tokens.
`TTDDLiveMetrics.decodeProgress` no longer overwrites the prefill count with the
full prompt length. A regression test,
`ServeCommandTests/testLiveMetricsPrefillRateUsesActuallyPrefilledTokens`,
confirms a 411-token/cache-hit-shaped request with one new token reports one
prefill token and a rate below 1000 tok/s.

The fix was deployed on all four nodes as `ttdd` SHA-256
`30655dd92c0c7e3df6597ce2bd8b14cc3b3aa02b1971ce2f1f31d7af54b86d67` from commit
`9c2e7364` after a coordinated four-rank restart. Live verification after the
restart: a 132-token prompt primed the cache (131 written tokens); the next
identical request hit 131 cached tokens, reported `prompt_tokens=132`, and
`ttdd-rank0.metrics.json` showed `prefill_tokens=1`, `prefill_elapsed_ms=112.8`,
and `prefill_tok_per_sec=8.86` while decoding. No >1500 tok/s spike reappeared.
The monitor's five-minute history can still retain an older spike until it ages
out or the user presses `r`.

## Tests

- `APIFeaturesTests`: 52 tests passed, including default cache TTLs, per-breakpoint
  TTL placement, tokenizer-boundary breakpoint rounding, and persisted rolling
  usage retention.
- `QwenCloudGatewayTests`: 20 tests passed.
- `DistributedModelRunnerTests`: 28 tests passed, including the new
  non-final-prefill-segment regression.
- Expanded focused suite on node1: **294 tests passed**, 0 failures; `ServeCommandTests` 14.
- SwiftLint clean; release build receipt generated.

The `ttdd-monitor` binary is v56 (SHA-256
`e673e6cd949b1d203122b5a4d0f57ff1ae7b114e6855b4022b47437cddb6f653`). The
earlier v45 layout change raised the card grid and separated Cluster Prefill;
v46 removed the subheader/rule and added the rolling token/cost lines; v47 added
the cache-hit percentage; v48–v53 format cost to two decimal places and allocate
component cents so the displayed components sum to the rounded total; v50 fixes
the `Cache Hit`/`Cache Read`/`Cache Write` label casing; v51–v53 align the
category columns across both lines and compact large token counts to K/M/B/T/P/E;
v54 moves the four card blocks up one line while keeping the footer anchored;
v55 moves the token/cost lines one line down; v56 changes the token window label
to `(1 Month)`. The
binary is installed on all four nodes. Node1's interactive monitor is launched
manually; the node2–node4 telemetry agents continue on their existing v44
process until their next supervisor restart.
