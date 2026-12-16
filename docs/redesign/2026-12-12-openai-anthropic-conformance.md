# OpenAI and Anthropic API conformance (2026-12-12)

Sources, fetched 2026-12-12: OpenAI `openai/openai-openapi` **master** (`openapi.yaml`,
`CreateChatCompletionRequest`, `CreateCompletionRequest`, `CreateResponse`,
`ModelResponseProperties`) and Anthropic `anthropics/anthropic-sdk-typescript`
**main** (`src/resources/messages/messages.ts`, `api.md`). Both are the current
published schemas, not a recollection.

Status: applicable surfaces are implemented as described below. Parameters landed in
`8eb6ab9f`; structured tool calls and log probabilities in the following change;
the 2026-12-16 updates add tool choice, Responses function/custom tools,
Anthropic tool history, schema-typed arguments, legacy functions, streaming
logprobs, structured outputs, remote media URLs, response chaining, thinking
signatures, incremental Responses/Anthropic SSE, reasoning-item history, durable
response storage, namespaces, client tool search and Qwen 4 template/tokenizer
compatibility. The final pass adds the distributed XGrammar token-mask engine
for structured outputs and forced/allowed tool choice, and live Responses and
Anthropic tool-call items; see
[distributed grammar-constrained decoding](2026-12-16-distributed-grammar-constrained-decoding.md).
The "TTDD" column records
the current state; what remains is listed at the end.

## 2026-12-16 Qwen 4 tooling compatibility

Qwen4-35B-A3B changes the model-side protocol in ways that affect these
endpoints: `<tool_call>`/`<think>` are special tokens, the legacy
`<tool_response>` wrapper is gone, tool results use `role: "tool"`, `developer`
maps to `system`, reasoning efforts are `xhigh`/`high`/`low`/`off` with default
`high`, and the compatibility template uses a reserved Jinja identifier.
TTDD now loads the Qwen 4 `tokenizer-compat` layout, preserves protocol special
tokens in generated text while still suppressing other controls, resolves both
Qwen 3.8 and Qwen 4 effort spellings, accepts `developer` and the `reasoning`
alias, sorts tool results by assistant call order before collecting media, and
shims the Qwen 4 template's `call` identifier for swift-jinja. The final pass
adds first-class `preserve_thinking` and the opt-in Qwen Cloud gateway (see
[Qwen4 cloud tools](2026-12-17-qwen4-cloud-tools-gateway.md)); local regex
custom grammars remain post-validated and self-hosted execution of Qwen Cloud
tools remains unavailable. See [Qwen 4 35B tooling and TTDD
compatibility](2026-12-16-qwen4-tooling-compatibility.md) for the research,
implementation details and remaining limits.

## 2026-12-16 tool-calling update

- **OpenAI Chat Completions:** `tool_choice` accepts `auto`, `none`, `required` and a named function. `none` removes the tools from the prompt; a named function filters the offered definitions; `required` and a named function add an internal system directive. `parallel_tool_calls: false` caps the returned call list at one. Later passes replace the directive-only behavior with forced assistant prefixes, then with XGrammar structural-tag token masks.
- **OpenAI Responses:** function tools are mapped to the Qwen tool template; `function_call` input items become assistant tool-call history, `function_call_output` becomes a tool message, responses emit `function_call` items, and streaming emits `response.function_call_arguments.*` events. `tool_choice` and `parallel_tool_calls` follow the Chat rules. Custom tools are added by the following hardening pass.
- **Anthropic Messages:** assistant `tool_use` and `thinking` blocks are preserved in history; `tool_result` blocks become structured tool messages with their `tool_use_id`; `tool_choice` supports `auto`/`any`/`tool`/`none` and `disable_parallel_tool_use`. Forced choices use the assistant-prefill mechanism described below.
- The server still does not execute function tools locally. Clients supply the results. Provider-managed built-in tools are forwarded to Qwen Cloud only when its opt-in gateway is configured; without a key they fail closed. Legacy `functions`/`function_call` are handled by the hardening pass.

## 2026-12-16 tool-calling hardening

- **Both standards:** Qwen `tool_call` output is accepted in the XML form and as JSON objects or arrays inside `<tool_call>`; XML parameter values are coerced to the JSON types declared by the tool schema (`integer`, `number`, `boolean`, `object`, `array`, `null`). Legacy OpenAI Chat `functions`/`function_call` requests and history are mapped onto the same tool pipeline and returned as legacy `function_call` responses. Unknown tools and unsupported built-in tool types still fail rather than being silently ignored.
- **OpenAI Chat Completions:** function and custom tool definitions are supported. `tool_choice` also accepts `allowed_tools` (the full tool list is kept for prompt-cache stability; output is filtered to the allowed subset) and custom choices. Custom calls are returned as `tool_calls` entries with `type: "custom"` and `custom: {name, input}`. Non-stream `tool_calls` omit the streaming-only `index`; the SSE path now parses the live content stream, emitting prose and each complete tool block before the rest of the answer finishes.
- **OpenAI Responses:** function and custom tools are supported, including `tool_choice` custom/allowed forms, `max_tool_calls`, custom-tool history and output items, and `response.custom_tool_call_input.*` events. Custom tools are exposed to Qwen as a function with one required string `input`; the function-call wrapper is token-constrained by XGrammar, while the custom input regex/Lark grammar remains a post-generation check.
- **Anthropic Messages:** `count_tokens` now renders the same Qwen prompt as inference (including tools, `tool_choice`, thinking and tool-use/result history) and estimates from that; it remains a character estimate, not tokenizer output.
- **Streaming status:** Chat and now Responses and Anthropic tool-call items are live at complete `<tool_call>` block boundaries. Text and reasoning were already live; the final pass emits complete tool items during generation (see below).

## 2026-12-16 gap-closure update

- **Structured outputs:** Chat `response_format`, Responses `text.format`, and Anthropic `output_config.format` accept `text`, `json_object`, and `json_schema`. A rank-0 XGrammar JSON-schema grammar now supplies the per-token vocabulary mask; thinking is disabled so the value starts at the first generated token. The system instruction, extraction and strict validator remain as the second authoritative check, and non-streaming responses still return canonical JSON. When automatic tool choice is also present, the grammar is the union of the JSON value and the allowed tool calls, so both arms are token-constrained. XGrammar ignores a few keywords that the validator still enforces (for example `not`).
- **Streaming logprobs:** `logprobs` and `top_logprobs` are supported with `stream: true` for Chat and Completions. The production service passes each generated token's log probability through the SSE path; reasoning and tool-call markup events are not given content logprobs.
- **Remote media URLs:** `image_url`, `file_url`, `video_url`, and Anthropic `source.type: "url"` are fetched over HTTP(S). The fetcher enforces a 64 MiB limit, request/resource timeouts, no embedded credentials, and a public-address check (loopback, private, link-local, CGNAT, multicast and documentation ranges rejected; `TTDD_REMOTE_MEDIA_ALLOW_PRIVATE=1` overrides for a trusted local test environment). Redirects are revalidated. The stream is still fetched synchronously in the HTTP handler.
- **Legacy OpenAI functions:** `functions`/`function_call`, legacy `function`-role history, legacy `function_call` assistant messages, `finish_reason: function_call`, and legacy streaming deltas are supported (see the hardening pass above).
- **Responses response storage:** `previous_response_id` chains are reconstructed from a bounded/TTL store; the follow-up pass makes it disk-backed by default (see below). `instructions` from the previous response are not carried over; stored input, assistant output, tool calls and tool results are. `store: false` responses are not retained.
- **Anthropic thinking history:** `thinking` blocks are signed (HMAC-SHA256) and non-empty signatures are verified; `redacted_thinking` blocks are preserved as a stable reasoning-history marker. Signature verification uses a fixed server-derived key (overridable with `TTDD_ANTHROPIC_THINKING_KEY`) and is not upstream Anthropic verification. The encrypted redacted payload is not decrypted or passed to Qwen.
- **Forced tool choice:** `tool_choice` for a named tool, `required`, or required `allowed_tools` still appends the Qwen assistant prefill, but the prefill is now the prefix of an XGrammar Qwen-XML structural-tag grammar. The grammar enforces the allowed tool names and each parameter schema through the four-rank token mask; the post-generation call checks remain. A no-parameter tool uses a prefix/suffix grammar without the empty `qwen_xml_parameter` conversion. Thinking is disabled for that turn. Parallel calls are allowed from one through the requested limit; without an explicit limit the grammar permits up to 8 calls (hard cap 32).

## 2026-12-16 streaming, history and persistence follow-up

- **Incremental Responses and Anthropic SSE:** reasoning and answer-text deltas were already live. Complete function/custom/tool-use blocks are now also emitted during generation at the parser's complete-block boundary, with stable item IDs and live argument/input deltas. Responses sorts the final `output` array by the actual SSE output indices; Anthropic closes an open thinking/text block before a tool block and opens a fresh block if text follows. Partial per-token XML arguments are still not streamed; a tool item appears when its complete block is parsed.
- **Responses reasoning items:** input `reasoning` items (summary and reasoning text; encrypted-only items keep a stable marker) become `reasoning_content` on the following assistant history. Generated reasoning is emitted as a `reasoning` output item and its summary is streamed with `response.reasoning_summary_text.*` events. `previous_response_id` chains retain it.
- **Durable Responses storage:** `previous_response_id` uses a bounded, TTL-limited on-disk store under Application Support by default (600/700 permissions) and is reconstructible by a new store/process. `TTDD_RESPONSE_STORE_DIR` relocates it, or `memory`/`off` restores process-local storage. Previous `instructions` remain intentionally uncarried.
- **OpenAI namespaces and tool search:** Responses `namespace` tools are flattened to `namespace.function` model names, and function/custom output items restore `name` plus `namespace`; namespaced history input maps back. Client-executed `tool_search` is exposed as a model tool and returns `tool_search_call` items; `tool_search_output` contributes loaded tools to the same request. Server-executed `tool_search` is accepted and served by eager loading of all declared tools (no `tool_search_call` trace item).
- **Tool-grammar and forced-choice enforcement:** forced `tool_choice` uses assistant prefill plus a distributed XGrammar structural-tag grammar; the adapters still reject a response with no call or an unknown call. Custom tools' regex grammars are compiled and checked after generation; invalid input fails the request. Lark grammars are still prompt-described only. This is token-level constrained decoding for the Qwen wrapper and parameter schema, with custom regex/Lark input left to the post-check.
- **Hosted tools:** a new opt-in Qwen Cloud gateway forwards Qwen Cloud's provider-managed tools (`web_search`, `web_extractor`, `code_interpreter`, image-search aliases, PDF parsing markers, MCP and file search where supported) and the configured cloud model, passing Qwen Cloud SSE/JSON through. Local self-hosted execution is still absent; other OpenAI hosted tools (computer use, image generation and provider-specific tools) remain unsupported. See [Qwen4 cloud tools](2026-12-17-qwen4-cloud-tools-gateway.md).

## Endpoints

| Endpoint | Spec | TTDD |
|---|---|---|
| `GET /v1/models` | OpenAI | ✅ |
| `GET /v1/models/{model}` | OpenAI | ✅ (with `shutdown_date`) |
| `POST /v1/chat/completions` | OpenAI | ✅ |
| `POST /v1/completions` | OpenAI | ✅ |
| `POST /v1/responses` | OpenAI | ✅ subset (see below) |
| `POST /v1/messages` | Anthropic | ✅ subset |
| `POST /v1/messages/count_tokens` | Anthropic | ✅ rendered-prompt character estimate (tools, tool_choice and tool history included; not tokenizer output) |
| `GET /health`, `GET /ready` | TTDD-local | ✅ |
| embeddings, images, audio, files, batches, fine-tuning, evals, realtime, live, assistants, threads, containers, vector stores, moderation, organization | OpenAI | **N/A** — no such model or service on this cluster |
| `GET /v1/models`, `GET /v1/models/{id}` | Anthropic | ⚠️ OpenAI-shaped `/v1/models` only; no `/v1/models/{id}` |
| Anthropic batches, files, skills, organizations | Anthropic | **N/A** |

## `POST /v1/chat/completions`

| Parameter | Spec | TTDD |
|---|---|---|
| `model`, `messages`, `stream` | required | ✅ |
| `max_tokens` | deprecated but present | ✅ |
| `max_completion_tokens` | **the current field** | ✅ decoded; wins over `max_tokens` |
| `temperature`, `top_p`, `seed` | ✓ | ✅ |
| `presence_penalty` | ✓ | ✅ |
| `frequency_penalty` | ✓ | ✅ per occurrence |
| `logit_bias` | ✓ | ✅ applies to unseen tokens too |
| `stop` | ✓ | ✅ up to 4, streaming-safe |
| `n` | ✓ | ✅ 1...8, indexed; seeds advance per choice |
| `logprobs`, `top_logprobs` | ✓ | ✅ per-token content logprobs; streaming included |
| `response_format` | ✓ (JSON mode / schema) | ✅ `text`, `json_object`, and `json_schema`; XGrammar token mask, extraction and strict validation |
| `stream_options` (`.include_usage`) | ✓ | ✅ usage only when requested, in a final empty-choices chunk |
| `tools`, `tool_choice` | ✓ | ✅ function and custom tools rendered; function output becomes `tool_calls[].function`, custom output becomes `tool_calls[].custom`; `finish_reason: tool_calls`. `tool_choice` supports `auto`/`none`/`required`/named function, `allowed_tools` and custom choices; named/required choices use assistant prefill plus XGrammar structural-tag/token masks and a missing/unknown call fails the response; regex custom grammars are validated after generation (Lark prompt-only). Qwen Cloud built-in declarations map to the opt-in cloud gateway |
| `parallel_tool_calls` | ✓ | ✅ `false` caps returned calls at one |
| `functions`, `function_call` | ✓ | ✅ legacy functions mapped to tools, `function_call` mapped to `tool_choice`, `function_call` history normalized; legacy responses use `function_call` and `finish_reason: function_call` |
| `user`, `metadata`, `store` | ✓ | ❌ ignored (no storage) |
| `modalities`, `audio`, `prediction`, `web_search_options`, `verbosity`, `service_tier`, `safety_identifier`, `prompt_cache_key`, `prompt_cache_retention`, `prompt_cache_options`, `moderation` | ✓ | **N/A / ignored** — no audio/web-search/multi-deployment surface |

TTDD-only extensions on this endpoint (not in the OpenAI spec): `top_k`, `min_p`,
`repetition_penalty`, `reasoning_effort`, `enable_thinking`, `chat_template_kwargs`.
`reasoning_content` in the message and delta is the de-facto convention for
reasoning, not an OpenAI field.

## `POST /v1/completions`

| Parameter | TTDD |
|---|---|
| `model`, `prompt`, `max_tokens`, `stream` | ✅ |
| `temperature`, `top_p`, `seed`, `presence_penalty` | ✅ |
| `stop` | ✅ |
| `n` | ✅ |
| `logprobs` | ✅ legacy shape, including streaming logprob chunks |
| `echo`, `best_of`, `suffix` | ❌ |
| `frequency_penalty`, `logit_bias`, `stream_options` | ✅ |
| `user` | ❌ ignored |

## `POST /v1/responses`

Decoded: `model`, `input` (text and item arrays), `instructions`,
`max_output_tokens`, `stream`, `store`, `temperature`, `top_p`,
`previous_response_id`, `parallel_tool_calls`, `truncation`, `metadata` (echoed),
`reasoning.effort`, `text.format` (`text`, `json_object`, `json_schema`), `tools`,
`tool_choice`, `max_tool_calls`.

| Surface | TTDD |
|---|---|
| Function, custom, namespace and tool-search tools | ✅ mapped to the Qwen tool template; custom tools become a function with a string `input`; namespaces flatten to `namespace.function` and restore the namespace on output; client `tool_search` returns `tool_search_call` and accepts loaded `tool_search_output`; server `tool_search` is eager-loaded. Qwen Cloud hosted tools use the opt-in gateway; without it they return a configuration error |
| `tool_choice` | ✅ `auto`/`none`/`required`/named function, named custom, and `allowed_tools`; named/required choices use assistant prefill plus XGrammar token masks and a missing/unknown call fails the response |
| `parallel_tool_calls` | ✅ `false` caps returned calls at one |
| `max_tool_calls` | ✅ caps returned tool calls |
| `function_call` / `custom_tool_call` input items | ✅ preserved as assistant tool-call history |
| `function_call_output` / `custom_tool_call_output` input items | ✅ mapped to structured tool messages |
| Response output | ✅ `reasoning`, message, `function_call` and `custom_tool_call` items, plus `tool_search_call` for client tool search |
| Streaming | ✅ reasoning, text and complete function/custom-tool input events live during generation; final output sorted by SSE output index |
| `reasoning` input items | ✅ summary/content becomes assistant `reasoning_content`; encrypted-only items keep a marker; generated reasoning is emitted as a `reasoning` item with live summary deltas |
| `previous_response_id`, `store` | ✅ bounded durable response chains under Application Support (`TTDD_RESPONSE_STORE_DIR` overrides; `memory`/`off` is process-local); previous `instructions` are not carried; `store:false` is not retained |
| `text.format` (structured outputs), `verbosity` | ✅ `text`/`json_object`/`json_schema` with XGrammar token mask, extraction and strict validation; auto tools use a JSON/tool-call grammar union; `verbosity` ignored |
| `include`, `conversation`, `context_management`, `background_options`, `prompt_cache_*`, `service_tier`, `image`, `access_programs`, `storage_routing`, `moderation`, `safety_identifier`, `user` | ignored / N/A |
| `usage.output_tokens_details.reasoning_tokens` | always `0` |

## `POST /v1/messages` (Anthropic)

| Parameter | Spec | TTDD |
|---|---|---|
| `model`, `max_tokens`, `messages`, `system` (string or blocks), `stream` | required | ✅ |
| `stop_sequences` | ✓ | ✅ |
| `temperature`, `top_p`, `top_k` | **no longer in the current schema** | ✅ (accepts them anyway) |
| `thinking` (`adaptive` / `disabled` / `between_tools`, `display: summarized\|omitted`) | ✓ | ⚠️ `disabled` turns the scratchpad off; adaptive/between_tools render as enabled; `display` ignored |
| `output_config.effort` (`low\|medium\|high\|xhigh\|max`) | ✓ **the current control** | ✅ mapped to the template's low/medium/xhigh |
| `output_config.format` (structured outputs) | ✓ | ✅ `json_object`/`json_schema` with XGrammar token mask and strict validation |
| `tools`, `tool_choice` | ✓ | ✅ tools rendered; output returned as `tool_use` blocks. `tool_choice` supports `auto`/`any`/`tool`/`none`; forced choices use assistant prefill plus XGrammar token masks; `disable_parallel_tool_use` caps calls. Server-side `web_search`/`web_fetch` declarations route to the opt-in Qwen Cloud gateway |
| `cache_control` markers | ✓ | ❌ ignored (the server's own prefix cache still applies) |
| `metadata`, `service_tier`, `container`, `inference_geo`, `speed`, `diagnostics`, `user_profile_id`, `workspace_id` | ✓ | ❌ ignored / N/A |
| content blocks: `text`, `image` (base64), `document` (base64/text) | ✓ | ✅ |
| content blocks: `tool_use`, `thinking`, `redacted_thinking` | ✓ | ✅ `tool_use`/`thinking` preserved; `tool_result` becomes structured tool messages; thinking signatures are generated/verified (non-empty only); `redacted_thinking` is preserved as a marker and its encrypted payload is not decrypted |
| `image`/`document` with `url` source | ✓ | ✅ fetched with public-address, redirect and 64 MiB limits |
| response `content[]`: `text` | ✓ | ✅ |
| response `content[]`: `thinking` (with `signature`) | ✓ | ✅ emitted before the text block with a generated signature, including streaming deltas |
| `usage`: `input_tokens`, `output_tokens` | ✓ | ✅ |
| `usage`: `cache_creation_input_tokens`, `cache_read_input_tokens`, `server_tool_use`, `service_tier` | ✓ | ✅ present (cache counters are 0; the server's prefix cache is not reported) |
| headers `anthropic-version` (required), `anthropic-beta`, `x-api-key` | ✓ | ignored (lenient) |
| SSE: `message_start`, `content_block_start/delta/stop`, `message_delta`, `message_stop` | ✓ | ✅ thinking/text deltas and complete tool blocks emitted live; open blocks are closed before a tool block |
| SSE: `ping`, `thinking_delta`, `signature_delta`, `input_json_delta` | ✓ | ✅ |

## Streaming, both APIs

- OpenAI Chat: `data: {chunk}` framing with `[DONE]` ✅; chunk `object` values,
  delta shape, final usage and `stream:true` logprobs ✅. Content and complete
  tool blocks stream as they become available.
- OpenAI Responses: SSE framing and the response event sequence ✅; reasoning,
  text and complete tool-call items are emitted while generation is running.
- Anthropic: `event:` + `data:` framing ✅; the six message/block events ✅;
  `ping`, thinking, signature and tool-input deltas ✅; blocks are emitted live
  and the final usage/stop reason follows them.
- Neither sends `retry:` or keep-alives; clients tolerate the absence.

## The four that broke clients (all fixed)

1. **`max_completion_tokens` is not decoded.** Current OpenAI-style clients send
   it, not `max_tokens`; without it the request runs to the 262,144 cap. TTDD's
   own OpenCode config papers over this with `maxTokensField: "max_tokens"`.
2. **`stop` is not decoded on either OpenAI endpoint.** A client that relies on a
   stop sequence gets a longer answer, silently. (Anthropic `stop_sequences` works.)
3. **`GET /v1/models/{id}` is missing**, and the `Model` object omits the current
   `shutdown_date` field.
4. **Anthropic `output_config.effort` is not decoded** while `temperature` /
   `top_p` / `top_k` — which the current schema no longer offers — are. A modern
   Anthropic client's effort setting is ignored.

## Next tier (partly fixed)

Now supported: the 2026-12-16 passes cover `tool_choice` (including
`allowed_tools`), Responses function and custom tools/history, Anthropic
structured tool-use history, rendered-prompt `count_tokens`, schema-typed and
JSON-style Qwen tool calls, legacy Chat functions, streaming logprobs,
structured-output request surfaces with strict validation, remote media URL
fetching, durable Responses response chains, incremental reasoning/text SSE,
Responses reasoning history, namespaces, client tool search, and Anthropic
thinking signatures/redacted-history markers. The last pass also adds the
distributed XGrammar token-mask path for structured outputs and forced/allowed
tool choice, and live Responses/Anthropic tool-call items.

Still open:

- **Remaining constraint limits:** XGrammar's JSON-schema subset does not cover
  every keyword the validator understands (for example `not`), so those
  features still rely on the post-check. Custom regex tool inputs and Lark
  grammars are not compiled into the distributed mask. Forced parallel-call
  grammars are finite (default 8, hard 32).
- Responses and Anthropic now emit complete tool items live, but partial
  per-token XML argument deltas are still held until the call block closes.
  Qwen Cloud hosted tools (web search/extraction, code interpreter, image search
  aliases, PDF content parsing, MCP and file search where Qwen Cloud supports
  them) are available only through the opt-in Qwen Cloud gateway; local
  self-hosted execution and other OpenAI hosted/server tools (computer use,
  image generation and provider-specific tools) remain unsupported.
- Responses `previous_response_id` storage is durable locally but process-owned
  (no shared/multi-node store), and previous `instructions` are intentionally not
  carried. Tool-search trace items are not included in stored response chains.
- Anthropic `redacted_thinking` encrypted data is not decrypted or passed to
  Qwen; signatures are local HMACs rather than upstream Anthropic verification;
  `count_tokens` remains an estimate rather than tokenizer output.

## Deliberately out of scope

Audio, image generation, embeddings, files, batches, fine-tuning, evals,
realtime/live, assistants/threads, containers, vector stores, moderation and the
organization admin surfaces: this cluster serves one text+vision model and has no
storage layer, tool executor, or second model to route to.
