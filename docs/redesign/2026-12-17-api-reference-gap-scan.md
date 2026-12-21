# OpenAI / Anthropic API-reference gap scan (2026-12-17)

Scope: scan the current OpenAI API reference and Anthropic (Claude Platform)
API reference for calls that are useful to TTDD's local OpenAI/Anthropic
compatible server, and recommend what to implement. This is a research report;
no API implementation was added by this scan.

Implementation follow-up (same day): the Batch A and follow-on state/tool items
were subsequently implemented in [Batch A, stateful clients and API
features](2026-12-17-batch-a-and-stateful-api-features.md), with the remaining
compatibility limits documented there.

The reference sites have moved: OpenAI now serves the reference under
`developers.openai.com` (the platform link redirects there), and Anthropic under
`platform.claude.com` (the docs.anthropic.com link redirects there).

Sources inspected:

- [OpenAI API reference index](https://developers.openai.com/api/reference/llms.txt)
- [OpenAI Responses input token count](https://developers.openai.com/api/reference/resources/responses/subresources/input_tokens/methods/count.md)
- [OpenAI Responses compact](https://developers.openai.com/api/reference/resources/responses/methods/compact.md)
- [OpenAI Get/Delete response and input items](https://developers.openai.com/api/reference/resources/responses/methods/retrieve.md)
- [OpenAI Conversations](https://developers.openai.com/api/reference/resources/conversations/methods/create.md)
- [OpenAI stored chat messages](https://developers.openai.com/api/reference/resources/chat/subresources/completions/subresources/messages/methods/list.md)
- [Anthropic API overview](https://platform.claude.com/docs/en/api/overview)
- [Anthropic Models list](https://platform.claude.com/docs/en/api/models/list.md)
- [Anthropic Files API](https://platform.claude.com/docs/en/build-with-claude/files.md)
- [Anthropic Message threads](https://platform.claude.com/docs/en/build-with-claude/message-threads.md)
- [Anthropic compaction](https://platform.claude.com/docs/en/build-with-claude/compaction.md)
- [Anthropic tool search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool.md)
- [Anthropic strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use.md)
- [Anthropic fine-grained tool streaming](https://platform.claude.com/docs/en/agents-and-tools/tool-use/fine-grained-tool-streaming.md)

## Bottom line

TTDD already covers the core generation surface: OpenAI Chat/Responses,
Anthropic Messages/count_tokens, structured outputs, tool calls, streaming,
cancellation, response chaining, namespaces/tool search, multimodal input and
the opt-in Qwen Cloud gateway. The valuable missing calls are concentrated in
**state management, token counting, model discovery, files, and long-running
agent features**, not in another text-generation endpoint.

Recommended implementation order:

1. **Responses input-token counting** (`POST /v1/responses/input_tokens`).
2. **Stored Responses read/delete/input-items endpoints** (`GET/DELETE
   /v1/responses/{id}`, `GET .../input_items`).
3. **Anthropic Models endpoints** (`GET /v1/models`, `GET /v1/models/{id}`).
4. **OpenAI Conversations API and the Responses `conversation` parameter**.
5. **Anthropic Message threads** (new beta `thread` request field), after
   request-header plumbing.
6. **Files APIs** (Anthropic first; possibly the OpenAI Files API as a shared
   local store).
7. **Strict tool use + fine-grained tool streaming** as feature-level parity.
8. **Compaction/context management** last, because of its model-specific and
   opaque state.

## P0 — high value, comparatively low risk

| Call/feature | Reference | TTDD today | Why and effort |
| --- | --- | --- | --- |
| `POST /v1/responses/input_tokens` | [count](https://developers.openai.com/api/reference/resources/responses/subresources/input_tokens/methods/count.md) | **Missing**; no OpenAI-side token count | Agents need to size prompts before generation. Reuse the Qwen tokenizer, system instructions, tool rendering and media accounting. Return `{object:"response.input_tokens",input_tokens:N}`. Low effort and no new model call. Counts must reflect the TTDD/Qwen prompt, not OpenAI's tokenizer. |
| `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`, `GET /v1/responses/{id}/input_items` | [retrieve](https://developers.openai.com/api/reference/resources/responses/methods/retrieve.md), [delete](https://developers.openai.com/api/reference/resources/responses/methods/delete.md), [input items](https://developers.openai.com/api/reference/resources/responses/subresources/input_items/methods/list.md) | TTDD has a durable `previous_response_id` store but only reconstructs messages for chaining. It has no response object, input-items, delete or list endpoints. | The store already exists; complete the API around it. Persist the raw response object and input-item list (with TTL/size limits already used by the store). Medium effort. This turns TTDD's existing response state into a standard Responses store. |
| `GET /v1/models`, `GET /v1/models/{model_id}` (Anthropic shape) | [models](https://platform.claude.com/docs/en/api/models/list.md) | Only OpenAI-shaped `/v1/models`; Anthropic clients get the wrong shape, and `/v1/models/{id}` is not handled for Anthropic. | Claude/Anthropic SDK clients use Models for discovery. Return the local `qwen3.8-flash-next` model and the optional Qwen Cloud model. Low effort once the router can see the `anthropic-version`/`x-api-key` headers to distinguish the client surface. |

**Prerequisite found during the scan:** `OpenAIClusterRouter.handle` currently
receives only method/path/body and the streaming writer. It does not receive
request headers. Anthropic beta headers, the Anthropic Models shape, message
threads, compaction, fine-grained tool streaming and some tool-search behavior
require header plumbing at the HTTP boundary. That plumbing is a small,
high-leverage change and should precede the beta/header-gated features.

## P1 — state, files and agent-client parity

| Call/feature | Reference | TTDD today | Recommendation |
| --- | --- | --- | --- |
| **Conversations API** (`/v1/conversations`, nested items) and the Responses `conversation` parameter | [Conversations](https://developers.openai.com/api/reference/resources/conversations/methods/create.md), [items](https://developers.openai.com/api/reference/resources/conversations/subresources/items/methods/list.md) | Missing. TTDD only has `previous_response_id` chaining. | Useful for clients moving from response-id chaining to the standard conversation object. Reuse the response store's bounded, durable design; add conversation/item objects and CRUD. This overlaps `previous_response_id`, so define one storage model rather than duplicating state. Medium-high effort. |
| **Anthropic Message threads** (`thread: {type:"create"}`/`continue`, beta header `message-threads-2026-08-12`) | [Message threads](https://platform.claude.com/docs/en/build-with-claude/message-threads.md) | Missing; TTDD Anthropic has no equivalent of Responses `previous_response_id`. | High value for long Claude-style agent loops because clients send only new messages. Implement on the existing response/thread store with a short TTL, header plumbing, create/continue and `thread_not_found` replay behavior. Beta; medium effort. |
| **Anthropic Files API** (`POST/GET/DELETE /v1/files`, content, list) | [Files](https://platform.claude.com/docs/en/build-with-claude/files.md) | Missing. TTDD accepts media by URL/base64 in Messages and Responses. | Useful for repeated documents/images (`file_id` references) and for code-execution outputs. Needs a local file store, MIME/size checks, TTL and a security model; TTDD has no request auth. Medium-high effort. OpenAI's Files API is a similar candidate if a shared cross-protocol file store is desired. |
| **OpenAI stored Chat messages** (`GET /v1/chat/completions/{completion_id}/messages`) plus Chat `store` | [messages](https://developers.openai.com/api/reference/resources/chat/subresources/completions/subresources/messages/methods/list.md) | Missing; Chat completions are not stored. | Lower priority than Responses because Chat Completions is legacy for new agents, but useful for OpenAI client compatibility and audit. Medium effort. |
| **Anthropic server-side tool search** (`tool_search_tool_regex_20251119` / `tool_search_tool_bm25_20251119`) | [tool search](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool.md) | Missing on Anthropic. OpenAI Responses has client `tool_search` and eager server `tool_search`. | Valuable when clients send very large tool catalogs; TTDD would need local catalog search and the `tool_reference`/tool-list expansion semantics. TTDD already proves the pattern for OpenAI. Medium effort; lower than state APIs. |
| **Anthropic strict tool use** (`strict: true` on tool definitions) | [strict tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/strict-tool-use.md) | Parsed/coerced types, but no grammar-enforced strict guarantee for automatic tool choice. | TTDD has XGrammar for structured/forced modes, so this is a natural extension. The hard part is enforcing schemas in auto tool-choice mode while allowing text/reasoning; forced/specific tool calls are already constrained. Medium effort. |
| **Fine-grained tool streaming** (`eager_input_streaming: true`; legacy beta header) | [fine-grained tool streaming](https://platform.claude.com/docs/en/agents-and-tools/tool-use/fine-grained-tool-streaming.md) | Local tool inputs arrive as complete blocks; tool items themselves are live. | Valuable for large tool arguments and latency-sensitive clients, but it needs an incremental XML/JSON argument parser rather than the current complete-block parser. Medium-high effort; not a new endpoint. |
| OpenAI prompt-cache controls (`prompt_cache_options`, `prompt_cache_breakpoint`) | [Responses create](https://developers.openai.com/api/reference/resources/responses/methods/create.md) | TTDD has an optional local prefix cache; no explicit breakpoint semantics. | Parameter-level opportunity: honor explicit cache markers with the local prefix cache. Lower priority than the state APIs and not a new endpoint. |

## P2 — context management and lower-value surfaces

| Call/feature | Reference | Assessment |
| --- | --- | --- |
| `POST /v1/responses/compact` and server-side `context_management` compaction | [compact](https://developers.openai.com/api/reference/resources/responses/methods/compact.md), [compaction guide](https://developers.openai.com/api/docs/guides/compaction.md) | Useful for long agents and TTDD's 262K ceiling, but the result is an opaque, encrypted compaction item plus configuration-update/additional-tool inputs. A local summarizer could implement a compatible-in-spirit compaction block, but exact OpenAI semantics and encrypted replay are nontrivial. High effort; defer until long-agent clients need it. |
| Anthropic compaction (on-demand `compaction` beta and threshold context management), context editing | [compaction](https://platform.claude.com/docs/en/build-with-claude/compaction.md) | Same tradeoff: model-driven summary blocks with beta headers and prefix/thinking constraints. High effort; defer. |
| Message Batches / OpenAI Batch API | OpenAI batches; Anthropic message batches | TTDD has one generation slot; batching adds async job state and queueing. Not useful until there is spare capacity or explicit batch demand. Low priority. |
| OpenAI response `background` + `cancel` endpoints | [cancel](https://developers.openai.com/api/reference/resources/responses/methods/cancel.md) | TTDD already supports in-flight cancellation on client disconnect. Background responses would require a background job store and a new scheduling model. Low priority. |
| OpenAI `GET /v1/chat/completions/{id}/messages` | see above | Covered under stored Chat messages; not a separate priority. |

## Not useful / deliberately out of scope for TTDD

- **Realtime / GPT-Live / WebSocket `responses/connect` and steering**: TTDD is a
  text-generation server with a four-node decode pipeline; realtime audio and
  low-latency WebSocket control are separate products. Not recommended.
- **Images, audio, video generation, speech, embeddings, reranking**: TTDD does
  not serve those model outputs; Qwen 3.8 Flash Next is a text+vision-input
  model with text output.
- **Vector stores, file search, containers, server-side computer use/image
  generation**: these depend on hosted indexes/sandboxes or additional models.
  Qwen Cloud hosted tools are already handled by the opt-in gateway, not by
  local TTDD code.
- **Agents API, Managed Agents, Skills, Sessions, Environments, Deployments,
  Memory Stores, Dreams**: hosted agent-platform APIs. TTDD is a model server,
  not an agent runtime; implementing these would duplicate a separate product.
- **Admin/Organization/RBAC, API keys, users, workspaces, spend limits,
  compliance, webhooks, telemetry, connectors, plugin marketplaces, MCP
  tunnels, workload identity federation, App Attest, commerce/ads**: control
  plane or unrelated products.
- **Evals and fine-tuning**: training/evaluation services, not serving.
- **OpenAI Batch and Anthropic Message Batches** (except as noted): lower
  priority than getting the state and tool surfaces correct.

## Suggested implementation batches

**Batch A (quick wins):**

1. Header plumbing into the router/adapters.
2. `POST /v1/responses/input_tokens`.
3. `GET /v1/responses/{id}`, `DELETE /v1/responses/{id}`, `GET
   /v1/responses/{id}/input_items` backed by an extended response store.
4. Anthropic `GET /v1/models` and `GET /v1/models/{id}`.

**Batch B (stateful agent clients):**

5. OpenAI Conversations API and Responses `conversation` support.
6. Anthropic Message threads (beta) over the same bounded state store.
7. Files API (Anthropic first; evaluate a shared OpenAI/Anthropic store).
8. Stored Chat Completion messages.

**Batch C (tool and context parity):**

9. Strict tool-use enforcement and fine-grained tool streaming.
10. Anthropic tool search.
11. Compaction and context-management features only after a client requirement
    and a clear design for the opaque compaction state.

The biggest win-to-effort items are Batch A. Batch B improves long-running
agent compatibility. Batch C is more specialized and should be driven by
actual client use rather than implemented speculatively.
