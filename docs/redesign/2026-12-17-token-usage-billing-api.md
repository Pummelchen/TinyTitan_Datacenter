# TTDD token usage and client-billing API (2026-12-17)

## Result

TTDD now exposes billing-oriented token usage through two read-only routes:

- `GET /v1/usage` — cumulative totals plus paged request records.
- `GET /v1/usage/{response_id}` — one request record by API response id.

Each record has the four billing columns requested for client billing:
uncached input, output, cache read, and cache write. Cache read and cache write
are disjoint from input, so the four columns add up to the total. The API also
returns `total_input_tokens` and `total_tokens` for reconciliation.

The API is now deployed on all four nodes; see the
[deployment record](2026-12-17-token-usage-billing-api-deployment.md).

## Endpoint contract

`GET /v1/usage` returns:

```json
{
  "object": "usage",
  "input_tokens": 10,
  "output_tokens": 20,
  "cache_read_tokens": 60,
  "cache_write_tokens": 30,
  "total_input_tokens": 100,
  "total_tokens": 120,
  "request_count": 1,
  "requests": [
    {
      "object": "usage.request",
      "id": "chatcmpl-...",
      "sequence": 1,
      "created_at": 1765950000,
      "endpoint": "/v1/chat/completions",
      "model": "qwen3.8-flash-next",
      "input_tokens": 10,
      "output_tokens": 20,
      "cache_read_tokens": 60,
      "cache_write_tokens": 30,
      "total_input_tokens": 100,
      "total_tokens": 120
    }
  ],
  "has_more": false,
  "next_cursor": 1,
  "latest_sequence": 1,
  "since": null,
  "until": null
}
```

`GET /v1/usage/{response_id}` returns one `usage.request` object. Unknown ids
return HTTP 404 with code `usage_not_found`.

### Query parameters

| Parameter | Meaning |
|---|---|
| `after` | Return records with `sequence` greater than this non-negative integer. |
| `limit` | Maximum records in the page, `0` through `1000`; default `100`. `limit=0` returns totals only. |
| `since` | Inclusive Unix timestamp lower bound on `created_at`. |
| `until` | Inclusive Unix timestamp upper bound on `created_at`. |

`request_count` and the token totals apply to the selected time window and are
not reduced by `after`/`limit`; `requests` is the paged slice. `latest_sequence`
is the latest record sequence in the process, and `next_cursor` can be fed back
as `after`.

## Counting semantics

- `cache_read_tokens`: prompt tokens restored from TTDD's local prefix cache.
- `cache_write_tokens`: prompt tokens newly captured into the local prefix
  cache on a miss or partial hit (the prefix beyond the restored length).
  Multiple breakpoints do not double-count, and a full hit counts zero.
- `input_tokens`: prompt tokens processed outside those cache categories.
- `output_tokens`: generated completion tokens.
- `total_input_tokens`: `input + cache read + cache write`.
- `total_tokens`: `total_input_tokens + output`.

OpenAI provider usage remains inclusive: `prompt_tokens`/`input_tokens` include
cached input, and `cached_tokens`/`cache_write_tokens` appear in the detail
object. Chat/Completions use `prompt_tokens_details`; Responses uses
`input_tokens_details`.

Anthropic provider usage uses disjoint input categories:
`input_tokens` is uncached input, with `cache_creation_input_tokens` and
`cache_read_input_tokens` reported separately. This applies to the final
message and the final SSE `message_delta` usage.

## Recording scope

TTDD records one usage record per top-level HTTP request that generated tokens.
For one request, multiple local or cloud generations performed on its behalf
(for example Responses threshold compaction or an Anthropic tool-search loop)
are aggregated into that request's record. The provider `usage` object returned
by that API response still describes its final generation, so the billing
record can be higher when TTDD performed extra server-side generation.

Qwen Cloud forwarded Chat Completions, Responses and Anthropic Messages calls
are included when the upstream JSON or SSE response reports usage. Direct
`/v1/embeddings` and `/v1/images/generations` provider responses are included
when upstream reports usage. Qwen Cloud helper calls made internally by local
vector-store search and local web-search retrieval are not included.

## Persistence and rolling retention

Rank 0 appends each billable record to `<metrics-dir>/ttdd-usage.jsonl` and
atomically rewrites `<metrics-dir>/ttdd-usage-monthly.json` every second. The
ledger and API retain a rolling `365/12`-day window; records older than that
fall out of the totals, query results, and the monitor summary. A restart
reloads the retained window and continues the record sequence. The summary
file is consumed by `ttdd-monitor` for its token, cache-hit, and cost lines.
There is still no reset API or client/API-key scoping. The per-response usage
fields remain the per-response source of truth.

## Implementation

- `Sources/CLI/OpenAIUsageLedger.swift` — thread-safe ledger, top-level request
  session, summary/record JSON routes, query validation.
- `Sources/CLI/QwenCloudUsage.swift` — JSON and SSE usage extraction for
  forwarded Qwen Cloud responses, with OpenAI-inclusive and Anthropic-exclusive
  normalization.
- `OpenAIGenerationResult` carries `cacheReadTokens`/`cacheWriteTokens` from the
  production `executeRequest` path.
- `Sources/CLI/OpenAIServer.swift` and `Sources/CLI/ProtocolAdapters.swift`
  record local generation usage and emit cache details in provider usage.
- `Sources/CLI/QwenCloudProviders.swift` and the Qwen Cloud forward path record
  upstream usage when present.

## Verification (node1)

- `APIFeaturesTests`: 52 tests, including usage-API shape, cumulative totals,
  per-record lookup, cursor/limit/time filtering, disjoint Anthropic input,
  cache details in Chat/Responses, and threshold-compaction aggregation.
- `QwenCloudGatewayTests`: 20 tests, including non-stream cloud usage, SSE
  Anthropic usage and embedding usage.
- `DistributedModelRunnerTests`: 28 tests, including the prefix-segment
  finalization regression exposed by the live cache test. Prefix-cache TTL
  refresh/expiry is covered in `DistributedBackendTests`.
- Expanded focused suite: **293 tests passed**, 0 failures; SwiftLint clean.

Deployment and live verification are recorded in
[token usage/billing API deployment](2026-12-17-token-usage-billing-api-deployment.md).
