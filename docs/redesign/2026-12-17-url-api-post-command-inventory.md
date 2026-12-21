# URL API POST endpoint and command inventory, and offline error-feedback brute force (2026-12-17)

Scope: every POST URL currently routed by TTDD's CLI server, the tool/command
surface those URLs accept, and an offline test matrix that calls the router
without a running TTDD cluster. The response contract adds a human-readable
`"<HTTP status> - <explanation>"` value to every error `code` so an LLM or a
coding agent can reason about the failure.

This inventory was revised after reading the router and the stateful/integration
handlers. The executable list is in
`Tests/RuntimeTests/URLAPIErrorBruteForceTests.swift`; the route count here and
the matrix are expected to stay in sync.

Status: the error-feedback hardening and the offline matrix are implemented and
tested in the CLI source, but were not deployed to the four live ranks during
this pass (TTDD was serving a prefill request). The deployed `ttdd` remains the
`006718e8` build until a later coordinated restart.

## Error feedback contract

Every error response now carries a non-empty `error.message` and a
`error.code` of the form:

```text
<HTTP status> - <short explanation>
```

Examples:

| Situation | HTTP | `error.code` |
| --- | ---: | --- |
| Unknown URL | 404 | `404 - endpoint not found` |
| Known URL, unsupported method | 405 | `405 - method not supported` |
| Unknown model | 404 | `404 - model not found` |
| Unsupported tool type | 400 | `400 - unsupported tool` |
| `tool_choice` names an unknown tool | 400 | `400 - tool not available` |
| Required tool produced no call | 500 | `500 - tool call unavailable` |
| `POST /v1/images/edits` (not implemented) | 501 | `501 - image edits not supported` |
| Qwen Cloud provider not configured | 503 | `503 - provider not configured` |

When an older specific identifier existed, it remains in the same error object
as an optional `legacy_code` (for example, `model_not_found` or
`thread_not_found`), while `code` is the new human-readable value. The
`message` property still contains the detailed endpoint-specific reason.
Anthropic-shaped errors put `message`, `code`, and `legacy_code` inside their
`error` object. Streaming error events and protocol-level HTTP errors use the
same code format. Remote Qwen Cloud error bodies forwarded by the gateway are
pass-through responses and do not receive this rewriting.

Known paths with the wrong method now return 405 before a dynamic response-ID or
resource lookup can turn the request into a misleading 404. Unknown paths keep
returning 404. The route families `/v1/files`, `/v1/conversations`, and
`/v1/vector_stores` validate their methods before looking up a resource.

## POST URL endpoints

Current status: 21 POST endpoint templates. The route's path template is shown;
concrete fake IDs were used in the offline matrix.

| POST endpoint | Purpose | Other methods on the same path |
| --- | --- | --- |
| `/v1/completions` | legacy OpenAI completion | — |
| `/v1/chat/completions` | Chat Completions, streaming, tool calls | — |
| `/v1/responses` | Responses generation, streaming, tools | — |
| `/v1/responses/compact` | Responses compaction | — |
| `/v1/responses/input_tokens` | Responses prompt token count | — |
| `/v1/responses/{response_id}/cancel` | cancel a background Responses job | — |
| `/v1/messages` | Anthropic Messages, streaming, tool use | — |
| `/v1/messages/count_tokens` | Anthropic prompt token count | — |
| `/v1/conversations` | create a Conversation | — |
| `/v1/conversations/{conversation_id}` | update Conversation metadata | GET, DELETE |
| `/v1/conversations/{conversation_id}/items` | add Conversation items | GET |
| `/v1/files` | upload a file (OpenAI multipart or Anthropic) | GET |
| `/v1/vector_stores` | create a vector store | GET |
| `/v1/vector_stores/{vector_store_id}` | update a vector store | GET, DELETE |
| `/v1/vector_stores/{id}/files` | attach a file | GET |
| `/v1/vector_stores/{id}/search` | vector search | — |
| `/v1/vector_stores/{id}/file_batches` | create a file batch | GET |
| `/v1/vector_stores/{id}/file_batches/{batch_id}/cancel` | cancel a file batch | — |
| `/v1/embeddings` | Qwen Cloud backed embeddings | — |
| `/v1/images/generations` | Qwen Cloud backed image generation | — |
| `/v1/images/edits` | explicitly unsupported; returns 501 | — |

GET/DELETE routes also covered by the wrong-method matrix:

- `/health`, `/ready`
- `/v1/models`, `/v1/models/{id}`
- `/v1/usage`, `/v1/usage/{id}`
- `/v1/chat/completions/{completion_id}/messages`
- `/v1/files/{file_id}`, `/v1/files/{file_id}/content`
- `/v1/vector_stores/{id}/files/{file_id}`,
  `/v1/vector_stores/{id}/files/{file_id}/content`
- `/v1/vector_stores/{id}/file_batches/{batch_id}`
- `/v1/responses/{response_id}`, `/v1/responses/{response_id}/input_items`

## Internal command and control surface

These are the model-facing command names and controls handled by the URL
surfaces above. Function names are arbitrary client-defined names; the names
below are the protocol/tool types recognized by TTDD.

### Local tool types

| Command / type | Surfaces | Meaning |
| --- | --- | --- |
| `function` | Chat, Responses, Messages | structured JSON function tool |
| `custom` | Chat, Responses | free-form tool, optionally regex-constrained |
| `namespace` | Chat, Responses | namespaced tool group |
| `tool_search` | Chat, Responses | client/server tool discovery command |
| `tool_search_tool_regex_20251119`, `tool_search_tool_bm25_20251119` | Messages | Anthropic server-side tool search |
| `web_search`, `web_search_preview` | Responses | local path that uses the configured Qwen Cloud web-search gateway |
| `file_search` | Responses | local vector-store file search |

### Qwen Cloud hosted commands

Chat hosted triggers: `web_search`, `web_search_preview`, `code_interpreter`,
`pdf_parsing`. The Chat planner also recognizes `web_extractor`,
`web_search_image`, `image_search`, `t2i_search`, `i2i_search`, `mcp`, and
`file_search` but rejects those on the Chat surface with an
`unsupported tool` error.

Responses hosted tools: `web_extractor`, `code_interpreter`,
`web_search_image`, `image_search`, `t2i_search`, `i2i_search`, `pdf_parsing`,
`mcp`, with `web_search`/`web_search_preview` and `file_search` handled through
the local Responses path above.

Anthropic hosted commands: `web_search`, `web_search_20250305`, `web_fetch`,
`web_fetch_20250910`, `web_extractor`, `pdf_parsing`, plus any type prefixed
`web_search_` or `web_fetch_`.

Qwen Cloud route selection can also be triggered by Chat's `enable_search` and
`enable_code_interpreter` booleans, or by naming the configured cloud model.

### Tool and protocol controls

| Control | Surfaces | Values / behavior |
| --- | --- | --- |
| `tool_choice` | Chat, Responses | `auto`, `none`, `required`, specific function/custom, `allowed_tools` with `mode: auto/required` |
| `tool_choice` | Messages | `auto`, `any`/`required`, `tool` with name, `none` |
| `parallel_tool_calls` | Chat, Responses | allow or disable parallel calls |
| `disable_parallel_tool_use` | Messages | disable parallel calls |
| `max_tool_calls` | Chat, Responses | cap returned tool calls |
| `strict` | Chat, Responses, Messages | schema/tool argument validation |
| custom tool `format` grammar | Chat, Responses | `regex` grammar and optional definition |
| `eager_input_streaming` | Messages | fine-grained tool-input streaming |
| legacy `functions` / `function_call` | Chat | legacy function-calling shape |
| function-call XML recovery | local Qwen generation | recovers `<parameter=NAME>` opening when closed by `</function>` |

The offline matrix sends each recognized type to Chat, Responses, and Messages,
plus unknown types such as `bogus_command`, `realtime`, `audio`, and
`computer_use`. Known local tools may produce a normal response; unsupported,
unavailable, or malformed commands must return the feedback contract above.

## Offline brute-force test

`Tests/RuntimeTests/URLAPIErrorBruteForceTests.swift` runs the router directly
with a fake `generateText` closure returning `"ok"`; it never contacts a live
TTDD rank, starts a model, or calls Qwen Cloud.

It covers:

1. Every known route in the inventory with every unsupported HTTP method
   (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`, `HEAD`, `OPTIONS`): 405 with
   `code == "405 - method not supported"`.
2. Every POST endpoint with an invalid JSON body: an error with a valid
   status-prefixed `code`, a non-empty `message`, and no null code.
3. Unknown URLs (`/v1/no-such-endpoint`, `/v2/chat/completions`,
   `/v1/chat/completions/extra`) with every method: 404 with
   `code == "404 - endpoint not found"`.
4. Specific semantic errors: image edits 501, unconfigured provider 503, unknown
   model 404 with `legacy_code == model_not_found`.
5. A command matrix across Chat, Responses, and Messages for local types,
   hosted types, Anthropic server tool types, and an unknown type. It accepts a
   successful generation for valid local commands and requires the feedback
   contract for every error.
6. Unsupported command types and invalid `tool_choice` values: 400 with a
   meaningful `code`; unsupported types specifically use
   `400 - unsupported tool`.
7. Malformed tool declarations (`42`, a string, `{}`, a type with no function
   body, and a function with no name): any error must carry the feedback
   contract.

Run offline from the CLI worktree (no TTDD service used):

```sh
swift test --filter URLAPIErrorBruteForceTests
```

The focused suite on node1 after this work: **310 tests passed**, including the
seven brute-force tests; `URLAPIToolCallRecoveryTests` (6) and
`OpenAIServerTests` (121) also remain green.

## Changes made by this hardening pass

- Added `Sources/CLI/APIErrorFeedback.swift` for the
  `<status> - <explanation>` code format.
- Applied it to the shared router, OpenAI/Anthropic adapters, Conversations,
  Files, vector stores, usage, chat stores, Qwen Cloud provider routes,
  background-response failures, HTTP parser errors, and streaming error events.
- Added `legacy_code` alongside the new `code` where an old identifier existed.
- Added early known-path method checks; known paths now return 405 instead of
  falling through to dynamic GET/DELETE route handlers or resource lookups.
- Added vector-store and Files-content method checks and moved Conversation
  item method checks before conversation lookup.
- Added error-code mappings for tool-choice, tool-validation, and Qwen Cloud
  hosted-tool errors.
- Added the offline route/command brute-force suite.

## Residual limits

- Remote Qwen Cloud gateway errors are forwarded as received; TTDD does not
  rewrite provider error bodies.
- The code format uses the HTTP status number as its numeric prefix. It is
  stable and self-describing but is not a separate registry of application
  error numbers.
- The matrix is a deterministic contract suite, not a random input fuzzer. New
  route templates, tool types, or protocol methods must be added to the arrays
  in `URLAPIErrorBruteForceTests` when introduced.
