# OpenAI and Anthropic API conformance (2026-12-12)

Sources, fetched 2026-12-12: OpenAI `openai/openai-openapi` **master** (`openapi.yaml`,
`CreateChatCompletionRequest`, `CreateCompletionRequest`, `CreateResponse`,
`ModelResponseProperties`) and Anthropic `anthropics/anthropic-sdk-typescript`
**main** (`src/resources/messages/messages.ts`, `api.md`). Both are the current
published schemas, not a recollection.

Status: the gaps below were closed in `8eb6ab9f` (binary `bba55c8f`, frozen gate
exact), except structured tool calls and `logprobs`, which are subsystems rather
than parameters. The "TTDD" column records the state **after** that change; the
gaps that remain are listed at the end.

## Endpoints

| Endpoint | Spec | TTDD |
|---|---|---|
| `GET /v1/models` | OpenAI | ✅ |
| `GET /v1/models/{model}` | OpenAI | ✅ (with `shutdown_date`) |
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
| `max_completion_tokens` | **the current field** | ✅ decoded; wins over `max_tokens` |
| `temperature`, `top_p`, `seed` | ✓ | ✅ |
| `presence_penalty` | ✓ | ✅ |
| `frequency_penalty` | ✓ | ✅ per occurrence |
| `logit_bias` | ✓ | ✅ applies to unseen tokens too |
| `stop` | ✓ | ✅ up to 4, streaming-safe |
| `n` | ✓ | ✅ 1...8, indexed; seeds advance per choice |
| `logprobs`, `top_logprobs` | ✓ | ❌ |
| `response_format` | ✓ (JSON mode / schema) | ⚠️ `text` accepted; JSON/schema → 400 |
| `stream_options` (`.include_usage`) | ✓ | ✅ usage only when requested, in a final empty-choices chunk |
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
| `stop` | ✅ |
| `n` | ✅ |
| `logprobs`, `echo`, `best_of`, `suffix` | ❌ |
| `frequency_penalty`, `logit_bias`, `stream_options` | ✅ |
| `user` | ❌ ignored |

## `POST /v1/responses`

Decoded: `model`, `input` (text and item arrays), `instructions`,
`max_output_tokens`, `stream`, `store`, `temperature`, `top_p`,
`previous_response_id`, `parallel_tool_calls`, `truncation`, `metadata` (echoed),
`reasoning.effort`, `text.format` (`text` only).

| Gap | Notes |
|---|---|
| `tool_choice` | accepted, not executed |
| `text.format` (structured outputs), `verbosity` | `json_schema` rejected with 400; verbosity ignored |
| `tools` execution | tools are never executed; the output has no `function_call` items |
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
| `tools`, `tool_choice` | ✓ | ❌ not executed |
| `cache_control` markers | ✓ | ❌ ignored (the server's own prefix cache still applies) |
| `metadata`, `service_tier`, `container`, `inference_geo`, `speed`, `diagnostics`, `user_profile_id`, `workspace_id` | ✓ | ❌ ignored / N/A |
| content blocks: `text`, `image` (base64), `document` (base64/text) | ✓ | ✅ |
| content blocks: `tool_use`, `thinking`, `redacted_thinking` | ✓ | ❌ **dropped** |
| `image`/`document` with `url` source | ✓ | ❌ base64 only |
| response `content[]`: `text` | ✓ | ✅ |
| response `content[]`: `thinking` (with `signature`) | ✓ | ✅ emitted before the text block, streaming deltas included |
| `usage`: `input_tokens`, `output_tokens` | ✓ | ✅ |
| `usage`: `cache_creation_input_tokens`, `cache_read_input_tokens`, `server_tool_use`, `service_tier` | ✓ | ✅ present (cache counters are 0; the server's prefix cache is not reported) |
| headers `anthropic-version` (required), `anthropic-beta`, `x-api-key` | ✓ | ignored (lenient) |
| SSE: `message_start`, `content_block_start/delta/stop`, `message_delta`, `message_stop` | ✓ | ✅ |
| SSE: `ping`, `thinking_delta`, `signature_delta`, `input_json_delta` | ✓ | ❌ |

## Streaming, both APIs

- OpenAI: `data: {chunk}` framing with `[DONE]` ✅; chunk `object` values and
  delta shape ✅; usage in the final chunk ✅.
- Anthropic: `event:` + `data:` framing ✅; the six message/block events ✅;
  `ping`, thinking and tool deltas ❌.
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
`cache_*` usage counters.

Still open, and deliberately left for their own change:

- **Structured tool calls.** `tools`/`tool_choice` are accepted but never rendered
  or executed, `<tool_call>` stays text, `capabilities.tools` stays false. This
  needs prompt rendering, `<tool_call>` argument parsing, `role: "tool"` handling
  and streaming `tool_calls` deltas.
- **`logprobs` / `top_logprobs`.** The per-token log probability needs a
  log-sum-exp reduction across the four shards, which the transport does not have;
  returning the raw argmax logit as a "logprob" would be wrong.
- Remote `url` media sources (`document`/`image`) stay rejected: the server does
  not fetch remote media by design.

## Deliberately out of scope

Audio, image generation, embeddings, files, batches, fine-tuning, evals,
realtime/live, assistants/threads, containers, vector stores, moderation and the
organization admin surfaces: this cluster serves one text+vision model and has no
storage layer, tool executor, or second model to route to.
