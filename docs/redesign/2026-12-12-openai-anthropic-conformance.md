# OpenAI and Anthropic API conformance (2026-12-12)

Sources, fetched 2026-12-12: OpenAI `openai/openai-openapi` **master** (`openapi.yaml`,
`CreateChatCompletionRequest`, `CreateCompletionRequest`, `CreateResponse`,
`ModelResponseProperties`) and Anthropic `anthropics/anthropic-sdk-typescript`
**main** (`src/resources/messages/messages.ts`, `api.md`). Both are the current
published schemas, not a recollection.

Verdict up front: **TTDD implements the core generation surfaces, but not every
parameter that applies to it.** Four gaps break current clients outright; the rest
are either model-inapplicable or unimplemented fidelity features.

## Endpoints

| Endpoint | Spec | TTDD |
|---|---|---|
| `GET /v1/models` | OpenAI | ✅ |
| `GET /v1/models/{model}` | OpenAI | ❌ **404** (no route) |
| `POST /v1/chat/completions` | OpenAI | ✅ |
| `POST /v1/completions` | OpenAI | ✅ |
| `POST /v1/responses` | OpenAI | ✅ subset (see below) |
| `POST /v1/messages` | Anthropic | ✅ subset |
| `POST /v1/messages/count_tokens` | Anthropic | ✅ (character estimate, not the tokenizer) |
| `GET /health`, `GET /ready` | TTDD-local | ✅ |
| embeddings, images, audio, files, batches, fine-tuning, evals, realtime, live, assistants, threads, containers, vector stores, moderation, organization | OpenAI | **N/A** — no such model or service on this cluster |
| `GET /v1/models`, `GET /v1/models/{id}` | Anthropic | ⚠️ OpenAI-shaped `/v1/models` only; no `/v1/models/{id}` |
| Anthropic batches, files, skills, organizations | Anthropic | **N/A** |

## `POST /v1/chat/completions`

| Parameter | Spec | TTDD |
|---|---|---|
| `model`, `messages`, `stream` | required | ✅ |
| `max_tokens` | deprecated but present | ✅ |
| `max_completion_tokens` | **the current field** | ❌ **not decoded** — a client sending only it gets the full 262,144 cap |
| `temperature`, `top_p`, `seed` | ✓ | ✅ |
| `presence_penalty` | ✓ | ✅ |
| `frequency_penalty` | ✓ | ❌ |
| `logit_bias` | ✓ | ❌ |
| `stop` | ✓ | ❌ **silently ignored** |
| `n` | ✓ | ❌ always one choice |
| `logprobs`, `top_logprobs` | ✓ | ❌ |
| `response_format` | ✓ (JSON mode / schema) | ❌ ignored |
| `stream_options` (`.include_usage`) | ✓ | ⚠️ ignored; usage is always in the final chunk |
| `tools`, `tool_choice`, `parallel_tool_calls`, `functions`, `function_call` | ✓ | ❌ `capabilities.tools: false`; `<tool_call>` stays text |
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
| `stop` | ❌ **ignored** |
| `n`, `logprobs`, `echo`, `best_of`, `suffix` | ❌ |
| `frequency_penalty`, `logit_bias`, `user`, `stream_options` | ❌ |

## `POST /v1/responses`

Decoded: `model`, `input` (text and item arrays), `instructions`,
`max_output_tokens`, `stream`, `store`, `temperature`, `top_p`,
`previous_response_id`, `parallel_tool_calls`.

| Gap | Notes |
|---|---|
| `truncation`, `tool_choice`, `metadata`, `reasoning` | not decoded; the response echoes `"reasoning": {"effort": null, "summary": null}` |
| `text.format` (structured outputs), `verbosity` | ignored |
| `tools` execution | tools are never executed; the output has no `function_call` items |
| `include`, `conversation`, `context_management`, `background_options`, `prompt_cache_*`, `service_tier`, `image`, `access_programs`, `storage_routing`, `moderation`, `safety_identifier`, `user` | ignored / N/A |
| `usage.output_tokens_details.reasoning_tokens` | always `0` |

## `POST /v1/messages` (Anthropic)

| Parameter | Spec | TTDD |
|---|---|---|
| `model`, `max_tokens`, `messages`, `system` (string or blocks), `stream` | required | ✅ |
| `stop_sequences` | ✓ | ✅ |
| `temperature`, `top_p`, `top_k` | **no longer in the current schema** | ✅ (accepts them anyway) |
| `thinking` (`adaptive` / `disabled` / `between_tools`, `display: summarized\|omitted`) | ✓ | ⚠️ accepted as an input block type but ignored; not configurable |
| `output_config.effort` (`low\|medium\|high\|xhigh\|max`) | ✓ **the current control** | ❌ **not decoded** |
| `output_config.format` (structured outputs) | ✓ | ❌ |
| `tools`, `tool_choice` | ✓ | ❌ not executed |
| `cache_control` markers | ✓ | ❌ ignored (the server's own prefix cache still applies) |
| `metadata`, `service_tier`, `container`, `inference_geo`, `speed`, `diagnostics`, `user_profile_id`, `workspace_id` | ✓ | ❌ ignored / N/A |
| content blocks: `text`, `image` (base64), `document` (base64/text) | ✓ | ✅ |
| content blocks: `tool_use`, `thinking`, `redacted_thinking` | ✓ | ❌ **dropped** |
| `image`/`document` with `url` source | ✓ | ❌ base64 only |
| response `content[]`: `text` | ✓ | ✅ |
| response `content[]`: `thinking` (with `signature`), `redacted_thinking`, `tool_use` | ✓ | ❌ reasoning is dropped, never returned as a block |
| `usage`: `input_tokens`, `output_tokens` | ✓ | ✅ |
| `usage`: `cache_creation_input_tokens`, `cache_read_input_tokens`, `server_tool_use`, `service_tier` | ✓ | ❌ absent |
| headers `anthropic-version` (required), `anthropic-beta`, `x-api-key` | ✓ | ignored (lenient) |
| SSE: `message_start`, `content_block_start/delta/stop`, `message_delta`, `message_stop` | ✓ | ✅ |
| SSE: `ping`, `thinking_delta`, `signature_delta`, `input_json_delta` | ✓ | ❌ |

## Streaming, both APIs

- OpenAI: `data: {chunk}` framing with `[DONE]` ✅; chunk `object` values and
  delta shape ✅; usage in the final chunk ✅.
- Anthropic: `event:` + `data:` framing ✅; the six message/block events ✅;
  `ping`, thinking and tool deltas ❌.
- Neither sends `retry:` or keep-alives; clients tolerate the absence.

## The four that actually break clients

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

## Next tier (fidelity, not breakage)

`n`, `logprobs`/`top_logprobs`, `frequency_penalty`, `logit_bias`,
`response_format`/`text.format`, `user`/`metadata` echo,
`stream_options.include_usage`, Anthropic thinking blocks with signature and the
`cache_*` usage counters, `document`/`image` URL sources, and structured tool
calls (which would also flip `capabilities.tools` to true).

## Deliberately out of scope

Audio, image generation, embeddings, files, batches, fine-tuning, evals,
realtime/live, assistants/threads, containers, vector stores, moderation and the
organization admin surfaces: this cluster serves one text+vision model and has no
storage layer, tool executor, or second model to route to.
