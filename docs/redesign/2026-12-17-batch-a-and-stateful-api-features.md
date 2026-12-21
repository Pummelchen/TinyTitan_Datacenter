# Batch A, stateful clients and API features (2026-12-17)

Implementation status of the OpenAI/Anthropic gap-scan items. This is source-only:
the running `ttdd` remains the `81cb7dd0` build and was not restarted or deployed.

## Implemented

### HTTP request plumbing
`OpenAIHTTPRequest` now parses case-insensitive request headers and the query
string while retaining the existing query-stripped router `path`. The router's
`handle` accepts both; the HTTP server passes them through. This enables
Anthropic beta headers and protocol-specific `/v1/models`, `/v1/files` and
`/v1/messages` handling.

### Anthropic Models
`GET /v1/models` and `GET /v1/models/{model_id}` return Anthropic-shaped
`ModelInfo` objects when the request is an Anthropic surface (`anthropic-version`,
`anthropic-beta`, or `x-api-key` without a bearer token). The list supports
`limit`, `after_id`, `before_id` and `lifecycle[]`; the local `qwen3.8-flash-next`
model and the optional Qwen Cloud model are advertised with capabilities derived
from the existing model matrix. OpenAI-shaped `/v1/models` remains unchanged.

### OpenAI Responses input token count
`POST /v1/responses/input_tokens` renders the same instructions, previous-response
chain, input items, tools and tool-choice directives as generation and returns
`{object: "response.input_tokens", input_tokens: N}`. The production service
wires the Qwen tokenizer through `countPromptTokens`; standalone routers use the
existing character estimate. Media accounting remains the existing 1,000 image /
1,500 PDF / 2,000 video token estimate. Anthropic `count_tokens` now uses the same
tokenizer path when wired.

### Stored OpenAI Responses
The bounded durable response store now persists the final wire response and the
request's own input items, in addition to the existing message chain. Added:

- `GET /v1/responses/{id}` — stored response object (with a reconstructed fallback
  for entries written before this change);
- `DELETE /v1/responses/{id}` — deletes the stored response and chain entry;
- `GET /v1/responses/{id}/input_items` — own request items plus the prior chain's
  input/output items, with `limit`, `order`, and `after` pagination.

### OpenAI Conversations
Added persistent bounded conversation storage and the complete conversation
surface used by the current API:

- `POST /v1/conversations` (metadata and up to 20 initial items);
- `GET`, `POST` (metadata update), `DELETE /v1/conversations/{id}`;
- `GET`, `POST /v1/conversations/{id}/items`;
- `GET`, `DELETE /v1/conversations/{id}/items/{item_id}`.

`Responses` accepts the `conversation` field (id string or `{id}` object):
conversation items are prepended to input, and the response's new input and
output items are appended after completion. `conversation` and
`previous_response_id` are rejected together. Storage is configurable with
`TTDD_CONVERSATION_STORE_DIR`, `TTDD_CONVERSATION_STORE_TTL_SECONDS` (default
seven days) and `TTDD_CONVERSATION_STORE_LIMIT`.

### Anthropic Message threads (beta)
`POST /v1/messages` accepts `thread: {type: "create"}` and
`thread: {type: "continue", previous_message_id: "..."}` with the
`message-threads-2026-08-12` beta header. A short-lived in-memory thread store
keeps the conversation, system prompt and tools for each latest assistant
message; continue sends only new messages. Expired/missing threads return HTTP
404 with error code `thread_not_found`; continue stores under the new response
id. TTL defaults to 3600 seconds and is configurable with
`TTDD_ANTHROPIC_THREAD_TTL_SECONDS`; the in-memory limit is
`TTDD_ANTHROPIC_THREAD_LIMIT` (default 512).

### Files API
A shared local file store backs both surfaces:

- `POST /v1/files` (multipart upload); `GET /v1/files`; `GET/DELETE
  /v1/files/{id}`; `GET /v1/files/{id}/content`;
- Anthropic metadata shape (`type`, `id`, `created_at`, `filename`, `mime_type`,
  `size_bytes`, `downloadable`, `expires_at`, list `next_page`) and OpenAI
  `FileObject` shape (`object`, `bytes`, `purpose`, `status`, etc.);
- multipart parsing supports the file field and the `purpose`, `expires_in_seconds`
  and `expires_after[seconds]` fields;
- uploads default to a seven-day lifetime, cap at 64 MiB per file and 512 files
  by default; configure with `TTDD_FILE_STORE_DIR`, `TTDD_FILE_STORE_TTL_SECONDS`,
  `TTDD_FILE_STORE_LIMIT` and `TTDD_FILE_STORE_MAX_BYTES`;
- OpenAI Responses `input_image`/`input_file`, Anthropic `image`/`document`
  sources and Chat `image_url`/`file` parts now resolve `file_id` through the
  store.

### Stored Chat Completions
Chat requests accept the `store` field (default true) and persist the request
messages plus the first choice's assistant message. Added
`GET /v1/chat/completions/{id}/messages` with OpenAI `list` pagination
(`after`, `limit`, `order`; default ascending) and `TTDD_CHAT_STORE_*` settings.

### Strict tool validation
Function tools marked `strict: true` are checked against their JSON Schema after
parser coercion in OpenAI Chat/Responses and Anthropic Messages. Invalid
arguments are rejected instead of being returned to the client. Forced/structured
modes continue to use the XGrammar token mask; automatic tool-choice mode relies
on this post-generation validation because an optional-text-plus-tool grammar is
not expressible as the current forced-only structural constraint.

### Fine-grained tool streaming
Anthropic requests can set per-tool `eager_input_streaming: true` or send the
`fine-grained-tool-streaming-2025-05-14` beta header. For those tools the
Anthropic SSE path fragments the tool input into multiple `input_json_delta`
events instead of one. The tool call is still parsed at the `</tool_call>`
boundary, so this is fragmented emission rather than per-token argument decoding.

### Anthropic tool search
Requests containing `tool_search_tool_regex_20251119` /
`tool_search_tool_bm25_20251119` entries are accepted. TTDD runs the
server-side search loop:

- the model initially sees only non-deferred tools plus a synthetic local
  search function; deferred tools are withheld;
- if the model calls the search function, TTDD searches names, descriptions and
  input schemas with the requested regex or BM25 query, loads matching tool
  definitions and continues generation with the search result in context;
- the returned content replaces each search call with `server_tool_use` and
  `tool_search_tool_result` blocks while preserving the model's text and final
  tool calls;
- the loop is capped at five search rounds and sums usage across the internal
  calls.

Streaming tool-search requests run the same server-side loop internally and
then emit the final merged message as Anthropic SSE events, including
`server_tool_use` / `tool_search_tool_result` blocks. The SSE stream is emitted
after the loop rather than as each intermediate round executes.

### Prompt-cache controls
OpenAI `prompt_cache_options`, `prompt_cache_retention` and
`prompt_cache_breakpoint`, and Anthropic `cache_control`, are parsed as a
per-request prefix-cache enable/disable policy. The policy is passed to the
production generation path and broadcast to workers as control frame kind 4 so
all ranks agree. Explicit OpenAI mode without a breakpoint disables the local
prefix cache; other explicit/implicit/Anthropic markers enable it. TTL values and
exact breakpoint positions were accepted but not yet honored by the single
snapshot prefix cache at the time of this batch; later provider-phase work and
`762a1652` added per-breakpoint TTLs, TTL refresh/expiry, tokenizer-safe
positions, and cache extension.

## Verification

- 18 new tests in `Tests/RuntimeTests/APIFeaturesTests.swift` cover header/query
  parsing, Anthropic Models, Responses input tokens and stored-response CRUD,
  Conversations, Message threads, Files/file_id media, Chat storage, strict tool
  validation, fine-grained fragments, search execution, prompt-cache policy
  parsing and control frames.
- Focused regression suite on node1: 224 tests passed, 0 failures (including
  `OpenAIServerTests`, `OpenAIServiceTransportTests`, `QwenCloudGatewayTests`,
  `ServeCommandTests`, parser tests and the distributed mask test).
- SwiftLint: clean.

## Known limits / follow-up

- Anthropic tool-search execution is implemented for both non-streaming and
  streaming requests; streaming runs the loop internally and emits SSE after
  completion rather than streaming each intermediate round.
- Fine-grained tool streaming still parses complete tool blocks before emitting
  argument fragments; true token-incremental JSON delta assembly is a follow-up.
- Strict automatic tool-choice validation rejects invalid calls after generation;
  it is not a token-level guarantee in automatic mode.
- Prompt-cache TTL and breakpoint positions are not represented by the current
  single-snapshot prefix cache.
- Files/Conversations/Chat stores have bounded defaults and are not yet exposed
  in the admin/project controls (there is no authentication layer).
