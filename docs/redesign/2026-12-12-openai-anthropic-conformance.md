# OpenAI and Anthropic API conformance (2026-12-12)

Sources, fetched 2026-12-12: OpenAI `openai/openai-openapi` **master** (`openapi.yaml`,
`CreateChatCompletionRequest`, `CreateCompletionRequest`, `CreateResponse`,
`ModelResponseProperties`) and Anthropic `anthropics/anthropic-sdk-typescript`
**main** (`src/resources/messages/messages.ts`, `api.md`). Both are the current
published schemas, not a recollection.

Status: applicable surfaces are implemented as described below. Parameters landed in
`8eb6ab9f`; structured tool calls and log probabilities in the following change;
the 2026-12-16 updates add tool choice, Responses function/custom tools,
Anthropic tool history, schema-typed arguments, legacy functions and broader
streaming support. The "TTDD" column records the current state; what remains is
listed at the end.

## 2026-12-16 tool-calling update

- **OpenAI Chat Completions:** `tool_choice` accepts `auto`, `none`, `required` and a named function. `none` removes the tools from the prompt; a named function filters the offered definitions; `required` and a named function add an internal system directive. `parallel_tool_calls: false` caps the returned call list at one. Tool choice is still a prompt directive, not constrained decoding, so the model can ignore a forced choice.
- **OpenAI Responses:** function tools are mapped to the Qwen tool template; `function_call` input items become assistant tool-call history, `function_call_output` becomes a tool message, responses emit `function_call` items, and streaming emits `response.function_call_arguments.*` events. `tool_choice` and `parallel_tool_calls` follow the Chat rules. Only `type: "function"` tools are supported.
- **Anthropic Messages:** assistant `tool_use` and `thinking` blocks are preserved in history; `tool_result` blocks become structured tool messages with their `tool_use_id`; `tool_choice` supports `auto`/`any`/`tool`/`none` and `disable_parallel_tool_use`. Forced choices use the same system-directive/filtering best effort.
- The server still does not execute tools. Clients supply the results. Built-in server tools (web search, file search, etc.) and legacy OpenAI `functions`/`function_call` remain unsupported.

## 2026-12-16 tool-calling hardening

- **Both standards:** Qwen `tool_call` output is accepted in the XML form and as JSON objects or arrays inside `<tool_call>`; XML parameter values are coerced to the JSON types declared by the tool schema (`integer`, `number`, `boolean`, `object`, `array`, `null`). Legacy OpenAI Chat `functions`/`function_call` requests and history are mapped onto the same tool pipeline and returned as legacy `function_call` responses. Unknown tools and unsupported built-in tool types still fail rather than being silently ignored.
- **OpenAI Chat Completions:** function and custom tool definitions are supported. `tool_choice` also accepts `allowed_tools` (the full tool list is kept for prompt-cache stability; output is filtered to the allowed subset) and custom choices. Custom calls are returned as `tool_calls` entries with `type: "custom"` and `custom: {name, input}`. Non-stream `tool_calls` omit the streaming-only `index`; the SSE path now parses the live content stream, emitting prose and each complete tool block before the rest of the answer finishes.
- **OpenAI Responses:** function and custom tools are supported, including `tool_choice` custom/allowed forms, `max_tool_calls`, custom-tool history and output items, and `response.custom_tool_call_input.*` events. Custom tools are exposed to Qwen as a function with one required string `input`; their grammar cannot be constrained by the engine.
- **Anthropic Messages:** `count_tokens` now renders the same Qwen prompt as inference (including tools, `tool_choice`, thinking and tool-use/result history) and estimates from that; it remains a character estimate, not tokenizer output.
- **Streaming status:** Chat tool calls are live at complete `<tool_call>` block boundaries. Responses and Anthropic still assemble a full model answer before emitting their (structurally correct) SSE event sequence. Forced `tool_choice` remains a prompt directive plus filtering/response filtering, not constrained decoding.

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
| `logprobs`, `top_logprobs` | ✓ | ✅ non-streaming; streaming returns 400 |
| `response_format` | ✓ (JSON mode / schema) | ⚠️ `text` accepted; JSON/schema → 400 |
| `stream_options` (`.include_usage`) | ✓ | ✅ usage only when requested, in a final empty-choices chunk |
| `tools`, `tool_choice` | ✓ | ✅ function and custom tools rendered; function output becomes `tool_calls[].function`, custom output becomes `tool_calls[].custom`; `finish_reason: tool_calls`. `tool_choice` supports `auto`/`none`/`required`/named function, `allowed_tools` and custom choices; forced choice is a best-effort prompt directive, not constrained decoding |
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
| `logprobs` | ✅ legacy shape |
| `echo`, `best_of`, `suffix` | ❌ |
| `frequency_penalty`, `logit_bias`, `stream_options` | ✅ |
| `user` | ❌ ignored |

## `POST /v1/responses`

Decoded: `model`, `input` (text and item arrays), `instructions`,
`max_output_tokens`, `stream`, `store`, `temperature`, `top_p`,
`previous_response_id`, `parallel_tool_calls`, `truncation`, `metadata` (echoed),
`reasoning.effort`, `text.format` (`text` only), `tools`, `tool_choice`,
`max_tool_calls`.

| Surface | TTDD |
|---|---|
| Function and custom tools | ✅ mapped to the Qwen tool template; custom tools become a function with a string `input`; unsupported tool types are rejected with 400 |
| `tool_choice` | ✅ `auto`/`none`/`required`/named function, named custom, and `allowed_tools`; forced choice is a best-effort prompt directive |
| `parallel_tool_calls` | ✅ `false` caps returned calls at one |
| `max_tool_calls` | ✅ caps returned tool calls |
| `function_call` / `custom_tool_call` input items | ✅ preserved as assistant tool-call history |
| `function_call_output` / `custom_tool_call_output` input items | ✅ mapped to structured tool messages |
| Response output | ✅ `function_call` items and `custom_tool_call` items, plus message text when present |
| Streaming | ✅ function-call and custom-tool input events (emitted after the full answer is assembled) |
| `reasoning` input items | ❌ ignored (not preserved in Qwen history) |
| `previous_response_id`, `store` | ❌ no response storage; values are decoded/echoed only where shown |
| `text.format` (structured outputs), `verbosity` | ❌ `json_schema` rejected with 400; verbosity ignored |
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
| `output_config.format` (structured outputs) | ✓ | ❌ |
| `tools`, `tool_choice` | ✓ | ✅ tools rendered; output returned as `tool_use` blocks. `tool_choice` supports `auto`/`any`/`tool`/`none`; forced choice is best-effort; `disable_parallel_tool_use` caps calls |
| `cache_control` markers | ✓ | ❌ ignored (the server's own prefix cache still applies) |
| `metadata`, `service_tier`, `container`, `inference_geo`, `speed`, `diagnostics`, `user_profile_id`, `workspace_id` | ✓ | ❌ ignored / N/A |
| content blocks: `text`, `image` (base64), `document` (base64/text) | ✓ | ✅ |
| content blocks: `tool_use`, `thinking`, `redacted_thinking` | ✓ | ✅ `tool_use` and `thinking` are preserved in history; `tool_result` becomes structured tool messages. `redacted_thinking` is dropped and thinking signatures are not verified |
| `image`/`document` with `url` source | ✓ | ❌ base64 only |
| response `content[]`: `text` | ✓ | ✅ |
| response `content[]`: `thinking` (with `signature`) | ✓ | ✅ emitted before the text block, streaming deltas included |
| `usage`: `input_tokens`, `output_tokens` | ✓ | ✅ |
| `usage`: `cache_creation_input_tokens`, `cache_read_input_tokens`, `server_tool_use`, `service_tier` | ✓ | ✅ present (cache counters are 0; the server's prefix cache is not reported) |
| headers `anthropic-version` (required), `anthropic-beta`, `x-api-key` | ✓ | ignored (lenient) |
| SSE: `message_start`, `content_block_start/delta/stop`, `message_delta`, `message_stop` | ✓ | ✅ |
| SSE: `ping`, `thinking_delta`, `signature_delta`, `input_json_delta` | ✓ | ✅ |

## Streaming, both APIs

- OpenAI Chat: `data: {chunk}` framing with `[DONE]` ✅; chunk `object` values,
  delta shape and final usage ✅. Content and complete tool blocks stream as they
  become available.
- OpenAI Responses: SSE framing and the response event sequence ✅, but the
  current implementation assembles the full answer before emitting events.
- Anthropic: `event:` + `data:` framing ✅; the six message/block events ✅;
  `ping`, thinking, signature and tool-input deltas ✅; the sequence is emitted
  after the full answer is assembled.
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

Now supported: `n`, `frequency_penalty`, `logit_bias`, `text` response format,
`metadata` echo, `stream_options.include_usage`, Anthropic thinking blocks and the
`cache_*` usage counters; plus the 2026-12-16 tool passes: `tool_choice`
(including `allowed_tools`), Responses function and custom tools/history,
Anthropic structured tool-use history, rendered-prompt `count_tokens`,
Chat schema-typed and JSON-style Qwen tool calls, legacy Chat functions, and
Anthropic `ping`/tool-input events.

Still open:

- **Streaming logprobs.** The token-level data is captured, but the per-delta SSE
  path does not carry it, so `logprobs` with `stream: true` is a 400 instead of a
  silently ignored field.
- **Remote `url` media sources** (`document`/`image`) stay rejected: the server
  does not fetch remote media by design, and only `data:` URLs are accepted.
- **Structured outputs** (`response_format` JSON/schema, `text.format`) are
  rejected: they need constrained decoding, which the engine does not have.
- OpenAI Responses server-side/built-in tools and `previous_response_id`
  persistence are not implemented. Responses reasoning items are not preserved
  in history, and Responses/Anthropic SSE is assembled rather than live. Custom
  tool grammars are not enforced by constrained decoding.
- Anthropic `redacted_thinking` history is dropped and thinking signatures are
  not verified; count_tokens remains an estimate rather than tokenizer output.
- Forced `tool_choice` is a prompt directive plus prompt/output filtering, not
  constrained decoding; the model can still ignore a forced choice.

## Deliberately out of scope

Audio, image generation, embeddings, files, batches, fine-tuning, evals,
realtime/live, assistants/threads, containers, vector stores, moderation and the
organization admin surfaces: this cluster serves one text+vision model and has no
storage layer, tool executor, or second model to route to.
