# Coding-session feature implementation progress (2026-12-17)

This is the provider/API expansion requested after the Batch A work. The running
`ttdd` is still the `81cb7dd0` build; these changes are source-only.

## Implemented in this phase

### Qwen Cloud image generation inside TTDD
`POST /v1/images/generations` now forwards the OpenAI-compatible image request
directly through TTDD's Qwen Cloud client:

- `TTDD_QWENCLOUD_IMAGE_MODEL` selects the image model (default
  `qwen-image-3.0-pro`);
- the client's model name is replaced with the configured image model;
- `image` is passed through for Qwen's text-to-image / image-to-image editing
  extension field;
- requests fail closed with 503 when no Qwen Cloud key is configured;
- `POST /v1/images/edits` currently returns 501 because Qwen Cloud's
  OpenAI-compatible image protocol uses `/images/generations` with the `image`
  field rather than OpenAI's multipart `/images/edits`.

### Qwen Cloud embeddings inside TTDD
`POST /v1/embeddings` forwards the OpenAI-compatible embedding request to Qwen
Cloud:

- `TTDD_QWENCLOUD_EMBEDDING_MODEL` selects the embedding model (default
  `text-embedding-v4`);
- the client's model name is replaced with the configured embedding model;
- it fails closed with 503 when no Qwen Cloud key is configured.

Both routes use the same Qwen Cloud bearer key and OpenAI-compatible base URL as
the existing gateway. Mocked `Send` transport tests verify URL, auth header,
rewritten model, and fail-closed behavior.

### Background Responses and cancel
`POST /v1/responses` accepts `background: true` and returns a queued response id;
generation runs on a background thread and writes the completed response under
that same id once it finishes. `GET /v1/responses/{id}` polls queued,
in-progress, cancelled or failed state, and
`POST /v1/responses/{id}/cancel` cancels the in-flight generation. A background
task that observes cancellation removes any late stored copy. `DELETE` of an
active background response cancels/removes the job.

### Prompt-cache policy, TTL, and reuse
Prefix caching is enabled by default. `TTDD_PREFIX_CACHE=0` disables the local
default; OpenAI `prompt_cache_options` and Anthropic `cache_control` can enable
or disable individual requests, and explicit OpenAI mode without a breakpoint
explicitly disables it. Requests with no cache fields use the provider default
TTL: OpenAI 30 minutes, Anthropic 5 minutes. OpenAI
`prompt_cache_options.ttl`, `prompt_cache_retention`, and per-breakpoint `ttl`,
plus Anthropic `cache_control.ttl`, are parsed separately for every breakpoint.
Breakpoints without their own `ttl` inherit the request-level TTL. The TTL is
broadcast to every rank and stored with each snapshot; expired snapshots are
discarded before restore, and a cache hit refreshes the selected entry's TTL.

TTDD prefills from the restored prefix to every remaining breakpoint and the
full prefix, so a partial hit now writes new longer snapshots instead of
stopping at the restored length. Text breakpoint ends are converted through a
prefix string tokenized together with the rendered prompt, then rounded to the
longest common token prefix; this avoids invalid positions at BPE merge
boundaries. Anthropic tool definitions and tool-use blocks use rendered
LCP boundaries. Cache-write accounting counts newly processed prefix tokens
(not restored tokens); multiple breakpoints do not double-count. Caching is
bypassed for media, MTP, constrained decoding, and prompts shorter than two
tokens, and snapshots remain in-memory and are lost on restart.

Live verification on the deployed build:
- default-on, no cache fields: a 17-token Chat prompt wrote 16 cache tokens on
  request 1 (3.31 s) and read 16 on request 2 (0.26 s);
- a 52-token two-suffix breakpoint test wrote 51 on request A, restored 40 and
  wrote 11 on request B, then read 51 and wrote 0 on request C, proving
  breakpoint-bounded restore and cache extension;
- an explicit 5-second TTL missed after a 7-second wait (both requests
  `cached_tokens=0`, `cache_write_tokens=96`), while a 30-minute TTL hit
  immediately;
- the TTL refresh/expiry path is covered by a backend test.

### Prompt-cache breakpoint positions
OpenAI Responses `prompt_cache_breakpoint` markers on input text content parts,
Chat Completions `prompt_cache_breakpoint` text parts, and Anthropic
`cache_control` text/thinking blocks now produce token positions from the
rendered prompt's tokenizer output, and Anthropic `cache_control` tool
definitions produce positions by locating their rendered tool-section boundary.
Image/document blocks use the vision media marker as their breakpoint token
sequence. Anthropic `tool_use` blocks now use the rendered tool-call boundary:
the message's tool-call list is truncated at the marked block and the common
token prefix with the full prompt gives the position. This covers non-terminal
parallel tool calls as well as terminal tool calls. The
positions are broadcast to every worker rank (control frame kind 6), their
per-breakpoint TTLs follow in kind 7, and the local prefix cache stores multiple
snapshots (up to 8). During prefix prefill,
TTDD prefills to each breakpoint, captures a snapshot, and continues to the full
prefix, so a later request can restore the longest matching breakpoint-bounded
prefix. Tool-use blocks that appear after other non-tool content are normalized
by TTDD's message conversion into the same rendered tool-call sequence.

After live testing exposed a `runFinished` failure when a breakpoint segment
ended on a stopping token, commit `28b8995f` made non-final prefill segments
pass `finalizesLastToken: false`; only the final prompt token can finish the
runner. The deployment and live cache-read/write verification are recorded in
the [billing API deployment record](2026-12-17-token-usage-billing-api-deployment.md).

### Anthropic context editing
Anthropic `context_management` edits are applied before generation:

- `clear_tool_uses_20250919` supports `trigger` (`input_tokens` or `tool_uses`),
  `keep`, `clear_at_least`, `exclude_tools`, and `clear_tool_inputs`;
- `clear_thinking_20251015` supports `keep` as `all` or `thinking_turns`;
- clearing uses the rendered prompt token count for trigger/clear accounting;
- applied edits are reported in the message's `context_management.applied_edits`;
- the `context-management-2025-06-27` beta header is required when
  `context_management` is supplied.

### Anthropic on-demand compaction
`"compaction": {"type": "summarize"}` is implemented with the
`compact-2026-09-04` beta header. The conversation is summarized through the
normal local generation path with a summarization instruction and tool calls
disabled; the response is a single signed `compaction` content block with
`stop_reason: "compaction"` and usage under `usage.iterations`. Streaming sends
the block whole as `content_block_start`/`content_block_stop`. Incoming
compaction blocks must be first, signed and unique; their summary is included in
later turns. Context editing, stop sequences, structured output and forced
tool choice are rejected on compaction requests. A non-blank
`compaction.instructions` value replaces the default summarization prompt.

### Anthropic threshold compaction
`context_management.edits` entries of type `compact_20260112` are implemented
with the `compact-2026-01-12` beta header and token counting through the normal
Anthropic count-tokens path. When the input crosses the configured trigger:

- `pause_after_compaction: true` returns a signed compaction block with
  `stop_reason: "compaction"`;
- non-pausing requests summarize older messages and continue generation with
  the signed compaction block prepended to the assistant output.

Incoming compaction blocks are accepted with either `compact-2026-09-04` or
`compact-2026-01-12`. A non-blank `compact_20260112.instructions` value replaces
the default summarization prompt for both pausing and continuing attempts.
Message threads require `pause_after_compaction: true` with no custom
instructions; the pausing compaction response is not stored in the thread store,
so continuing from its response id returns `thread_not_found`.

### Anthropic background compaction
Background compaction is a client-side orchestration pattern, not an additional
Messages API endpoint. The client snapshots the messages it wants summarized,
sends a normal on-demand compaction request (`compaction: {"type": "summarize"}`
with the `compact-2026-09-04` beta header), continues appending turns to its
full history, and — when the signed compaction block returns — replaces exactly
the messages it sent with that block while keeping later turns. TTDD provides
the required on-demand endpoint and accepts signed compaction blocks in later
requests; the tests verify signed compactions, continuation from a compaction
block, and a client-side background swap that keeps a later turn while replacing
the summarized messages. Local generation remains serialized by TTDD's single
model slot, so a normal request issued while a compaction request is running
may wait behind it. No separate background-compaction server API exists.

### OpenAI Responses standalone compaction
`POST /v1/responses/compact` is implemented. The input conversation is
summarized through the normal local generation path; the endpoint returns a
`response.compaction` object with a `compaction` output item whose
`encrypted_content` is AES-GCM protected and `usage` from the summarization
call. Response input items of type `compaction` are decrypted and included as
assistant context. This is the standalone endpoint; OpenAI
`context_management` thresholds remain open. An explicit
`{"type": "compaction_trigger"}` final input item is implemented: the response
object carries the encrypted compaction item instead of a normal assistant
message.

### Qwen Cloud vector stores
TTDD now has a local vector-store API backed by Qwen Cloud embeddings:

- vector-store create/list/retrieve/update/delete;
- vector-store file attach/list/retrieve/delete/content;
- file-batch create/list/retrieve/cancel (synchronous processing);
- `/v1/vector_stores/{id}/search` with cosine ranking;
- attribute comparison/compound filters and `ranking_options.score_threshold`;
- persisted file/chunk metadata under `TTDD_VECTOR_STORE_DIR` (or the
  Application Support default);
- embeddings use `QwenCloudGateway.embed(inputs:)` and
  `TTDD_QWENCLOUD_EMBEDDING_MODEL`; missing gateway returns 503.

Ingestion currently requires UTF-8 text files. Responses `file_search` tools now
trigger a local server-side retrieval before generation: TTDD searches the
listed vector stores, injects the retrieved snippets into the instructions,
removes the hosted tool from the local tool plan, and emits a
`file_search_call` output item with queries/results. This is a one-shot
retrieval step, not yet a multi-round hosted-tool loop; filters/ranking options
and cloud-model file_search forwarding are unchanged.

### Local Qwen Cloud-backed web search
Responses `web_search` and `web_search_preview` tools are handled by the local
responses path when the request targets the local model: TTDD calls Qwen Cloud's
hosted `web_search` through `QwenCloudGateway.webSearch(query:)`, injects the
answer and source URLs into the instructions, removes the hosted tool from the
local tool plan, and emits a `web_search_call` output item. Cloud-model requests
still forward the original request to Qwen Cloud. Non-web hosted tools retain
the existing forwarding path.

### OpenAI context_management threshold compaction
For stateless input-array requests, `context_management` entries of type
`compaction` with `compact_threshold` now trigger a pre-generation compaction.
The rendered input token count uses the same prompt counter as
`/v1/responses/input_tokens`. All but the last input item are summarized and
replaced with an AES-GCM compaction item; the response output includes that item
before the assistant output, and streaming emits a compaction output item.

`previous_response_id` and `conversation` chains are now included: the
summarization pass keeps the chain so the summary covers prior history, and the
final generation replaces it with the compaction item plus the current input.
Input strings work with a chain (no-chain input strings have nothing to
compact). When a server `file_search` or `web_search` step injects context,
TTDD re-enters the Responses threshold check before the final generation
iteration; crossing the threshold then compacts and preserves the search output
item, background response id and any other prepended output items.

### Already provided by the opt-in gateway
Qwen Cloud's hosted web-search/extraction and cloud-model requests are already
forwarded by the existing gateway. Image generation and embeddings now have
native TTDD endpoints rather than requiring the caller to talk to Qwen Cloud
directly.

## Known limitation beyond this goal

- Multi-round Responses `file_search` and local web-search tool loops are not
  implemented. Each request performs one retrieval round and returns the model's
  answer; a client can issue another request for more retrieval. The provider
  image/embedding routes avoid adding local image or embedding models, which the
  current 8 GiB nodes do not have.

## Verification

- `APIFeaturesTests` now has 52 tests (background/cancel, context editing, Anthropic/OpenAI compaction, thresholds, cache breakpoints including non-terminal tool-use blocks, vector-store/file_search and web-search tests).
- Expanded focused regression suite on node1: 293 tests passed, 0 failures.
- SwiftLint clean.
