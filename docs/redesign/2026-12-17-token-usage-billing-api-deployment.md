# Token usage/billing API deployment and live verification (2026-12-17)

## Deployed state

All four nodes now run the `ttdd` release built from source commit
`006718e8e569314f1bf9b734d5765a3c35a94f1f`:

| Item | Value |
|---|---|
| Source commit | `006718e8` (`fix(tool-calls): recover function tag written as parameter`) |
| Deployed binary SHA-256 | `1b76b07ba1097eccd46d37beb23a41e377d0200c0e2792d0553dea92e8274598` |
| Binary size | 20,294,520 bytes |
| Build receipt SHA-256 | `f4a9b2c09058ed6d1178d5d92068b3546e1ec9bbffe3d87220fe0818df62941e` |
| Build log SHA-256 | `b3fd3ad1736ba5dfa1199e19d02308080a250b8cac12707fce33a283b750490a` |
| Rollback copy | `~/Downloads/TTDD/bin/ttdd-prev`, SHA-256 `57cf7cfde1dd4bfce424c812b638bfb0642d3d39ff13092303b9d7e92ca35373` (`81cb7dd0`) on all four nodes |

The release was built on node1 from a clean shallow clone of
`audit/2026-12-14` checked out as local `main`, using
`tools/build_m2_release.py` with Swift 6.4.2 and the normal release flags
(`-O`, `-target-cpu apple-m2`, warnings-as-errors, and `-O2` for C/C++/TB4NetC).
The rebuilt command had 72 Swift and 31 C compiler invocations.

The new binary and receipt were copied to all four nodes and activated by
stopping all four ranks together; the pre-GUI supervisors then relaunched them
together on the new binary. `/ready` returned HTTP 200 after the restart. The
current build includes the cache-aware prefill metric fix, destructive usage
reset from the monitor, malformed tool-call recovery, and all prior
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

### Destructive rolling-usage reset from monitor v57

Monitor v57's `r` key now clears the five-minute histories and writes
`ttdd-usage-reset.request` beside the rolling usage summary. TTDD rank 0 consumes
the request on its one-second ledger tick: it clears the in-memory records,
truncates `ttdd-usage.jsonl`, zeros the monthly totals, rewrites
`ttdd-usage-monthly.json`, and removes the request file. `/v1/usage` then returns
no records and zero totals. While the request file exists the monitor renders
zero tokens and cost immediately. This intentionally erases all stored
token/cost history for the rolling window.

The server path is covered by
`APIFeaturesTests/testBillingUsageLedgerResetsUsageFromRequestFile`; the monitor
zero-display path was checked against a copy of the production summary with a
pending reset file. The feature was deployed as `ttdd` SHA-256
`0c66c80927d1147d0b1cdb2574e00a9c0bd2a4556d96b1ab40660f49e72a051d` from commit
`46768e43` and monitor v57 (`f78c1537…`) after a coordinated four-rank restart.
The existing production ledger was left intact during deployment (eight records);
it is cleared only when the user presses `r` in a relaunched monitor.

### Monitor v57 startup SIGKILL from in-place overwrite

After the monitor v57 deployment, starting `/Users/node1/Downloads/TTDD/bin/ttdd-monitor`
failed immediately with `zsh: killed ttdd-monitor`. The unified log showed
`CODE SIGNING: cs_invalid_page ... denying page sending SIGKILL` for the monitor.
The binary itself was valid (`codesign --verify` passed), but it had been copied
over the path while the previous monitor was still running. Reinstalling the
same v57 hash into a fresh inode on all four nodes (`mv` a new file into place)
fixed the launch. Interactive v57 then ran and its `r` key wrote the expected
reset request in a temporary usage directory. No source or binary hash changed:
monitor v57 remains `f78c1537…`.

### Monitor v58 per-model cost separation

`ttdd-monitor` v58 replaces the single Qwen-priced cost line with separate
detailed lines for the two local model families:

- `COST QWEN 3.8 (USD)` — input $0.150, output $0.470, cache read $0.016,
  cache write $0.200 per 1M tokens (unchanged).
- `COST MISTRAL NANO (USD)` — uncached input $0.105, output $0.300, cache read
  $0.0125, and cache write $0.105 per 1M tokens. There is no separate
  cache-creation fee: TTDD cache-write tokens are newly processed prompt tokens
  and use the normal input rate.

The combined `TOKENS (1 Month)` line is unchanged. The current monthly summary
still stores only aggregate totals, so the monitor derives per-model totals from
`ttdd-usage.jsonl` using each record's model name, filters records to the
summary's rolling window, and caches the parsed record list by file
size/modification time. Records whose names contain `mistral` or `nemochonk`
use the Nano rates; the remaining records use the Qwen 3.8 rates. If no sibling
ledger exists, the old behavior is retained by billing the aggregate as Qwen
3.8. A pending reset still zeroes both model lines immediately.

Validation on node1:

- Synthetic pair: 1,000,000 tokens in each of input, output, cache-read, and
  cache-write categories for both models. The monitor rendered
  `COST QWEN 3.8 (USD) Total $0.84` (Input $0.15, Output $0.47, Cache Read
  $0.02, Cache Write $0.20) and `COST MISTRAL NANO (USD) Total $0.52`
  (Input $0.11, Output $0.30, Cache Read $0.01, Cache Write $0.10). All
  component cents sum to the displayed model total.
- Live usage summary: the monitor rendered Qwen 3.8 `Total $0.21` and Mistral
  Nano `Total $0.00`, with the existing `TOKENS` line at 7.53M and 96% cache
  hit.

The source build ran on node1 through `tools/build_ttdd_monitor.sh`; the v58
binary is `3ebfc54790948a71412a7b71d25a230ebdf0f5fb6c2d71abe5ad361548fed21b`.
No TTDD serving rank was restarted for this change.

### Malformed Qwen function tag recovery (006718e8, deployed)

An OpenCode session (`ses_d7d779293ffeNuGfBKJLwoq9hT`) ended without executing
its last command. The assistant's final API response contained raw text:

```
<tool_call>
<parameter=shell>
<parameter=command>
...
</parameter>
</function>
</tool_call>
```

The Qwen model emitted the function tag as `<parameter=shell>` instead of
`<function=shell>`. `QwenToolCallParser` treats malformed blocks as answer text,
so OpenCode received the block as text, recorded `finish: stop`, and showed the
command without a tool card. The session data itself was intact; the 10:20 turn
predated this deployment and was not caused by the monitor/usage-reset work.
The request had a 69,595-token prompt, 68,675 cached tokens, and 720 output
tokens in `ttdd-usage.jsonl`.

`006718e8` makes `QwenToolCallParser` accept an opening `<parameter=NAME>` as the
function name when the block closes with `</function>`, recovering the function
name and arguments. Streaming uses the same parser. Regression tests cover the
non-streaming and streaming paths; route-level coverage is in
`URLAPIToolCallRecoveryTests`. For the already-stored turn, OpenCode must
retry/revert the final assistant message; the deployed parser fixes future
retries but does not rewrite existing session history.

## Tests

- `APIFeaturesTests`: 53 tests passed, including default cache TTLs, per-breakpoint
  TTL placement, tokenizer-boundary breakpoint rounding, persisted rolling
  usage retention, and destructive reset from the request file.
- `QwenCloudGatewayTests`: 20 tests passed.
- `DistributedModelRunnerTests`: 28 tests passed, including the new
  non-final-prefill-segment regression.
- `ToolCallParserTests`: 10 tests passed; `QwenStreamingToolCallParserTests` 5 tests
  passed.
- Expanded focused suite on node1: **310 tests passed**, 0 failures; `ServeCommandTests` 14;
  `URLAPIToolCallRecoveryTests` 6; `URLAPIErrorBruteForceTests` 7.
- SwiftLint clean; release build receipt generated.

The `ttdd-monitor` binary is v58 (SHA-256
`3ebfc54790948a71412a7b71d25a230ebdf0f5fb6c2d71abe5ad361548fed21b`). The
earlier v45 layout change raised the card grid and separated Cluster Prefill;
v46 removed the subheader/rule and added the rolling token/cost lines; v47 added
the cache-hit percentage; v48–v53 format cost to two decimal places and allocate
component cents so the displayed components sum to the rounded total; v50 fixes
the `Cache Hit`/`Cache Read`/`Cache Write` label casing; v51–v53 align the
category columns across both lines and compact large token counts to K/M/B/T/P/E;
v54 moves the four card blocks up one line while keeping the footer anchored;
v55 moves the token/cost lines one line down; v56 changes the token window label
to `(1 Month)`; v57 makes `r` clear the five-minute histories and write the
destructive rolling-usage reset request; v58 separates Qwen 3.8 and Mistral
Nano costs (the extra cost row reduces the card area by one line). The v58
binary is installed on node1 for the interactive monitor; node2–node4 retain
the v57 telemetry-agent binaries until the monitor rollout is extended. Node1's
currently running interactive monitor was left on its existing v57 process so
the open terminal is not interrupted; relaunching it picks up v58.
