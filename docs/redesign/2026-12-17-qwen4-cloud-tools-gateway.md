# Qwen4 cloud tools, reasoning controls and the opt-in Qwen Cloud gateway (2026-12-17)

Status: source-only implementation and tests on `node1`. The running TTDD
deployment remains the `81cb7dd0` build and was not restarted, rebuilt, or
otherwise changed.

Qwen4-35B-A3B itself still uses the standard OpenAI-compatible tool protocol.
Its open-weight XML `<tool_call>` form is already handled by TTDD's native
parser; vLLM's `--enable-auto-tool-choice --tool-call-parser qwen4` and
SGLang's `--tool-call-parser qwen4` are inference-engine flags and are not used
by TTDD's custom runner. What was still missing in TTDD was the set of
provider-managed Qwen Cloud tools and the explicit `preserve_thinking`
request control.

## Qwen4 tooling and reasoning

- The native parser accepts Qwen4's special-token XML tool calls and keeps the
  Qwen4 tokenizer/template compatibility already committed in `d63accc3`.
- `reasoning_effort` continues to accept the union of Qwen 3.8 and Qwen 4
  spellings; the loaded template resolves the spelling (`high` for Qwen 4,
  `xhigh` for Qwen 3.8) and `off`/`none` disable thinking.
- `preserve_thinking` is now a first-class top-level request field on Chat
  Completions, Responses and Anthropic Messages (Anthropic also accepts it in
  its `count_tokens` estimate), in addition to `chat_template_kwargs`. It
  defaults to true, matching the Qwen4 template; setting it false stops prior
  assistant reasoning from being re-rendered into the prompt.

## Opt-in Qwen Cloud gateway

A self-hosted model does not inherit Qwen Cloud's hosted tools. TTDD therefore
adds an explicitly configured bridge. With a key present, requests that use a
hosted tool or name the configured cloud model are forwarded to Qwen Cloud;
ordinary local-model requests never leave the cluster.

Node1 package/runtime requirements for this gateway and for client-side tool
execution are audited in [Node1 LLM tooling prerequisites](2026-12-17-node1-llm-tooling-prerequisites.md).

### Configuration

| Variable | Meaning | Default |
| --- | --- | --- |
| `TTDD_QWENCLOUD_API_KEY` (or `DASHSCOPE_API_KEY`) | Qwen Cloud API key; presence enables the gateway | unset (disabled) |
| `TTDD_QWENCLOUD_BASE_URL` | OpenAI-compatible base URL, including `/compatible-mode/v1` | Singapore `https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1` |
| `TTDD_QWENCLOUD_ANTHROPIC_BASE_URL` | Anthropic-compatible base URL | derived from the OpenAI base (`/apps/anthropic`) |
| `TTDD_QWENCLOUD_MODEL` | Cloud model used for forwarded requests and advertised as `qwen4-35b-a3b` | `qwen4-35b-a3b` |
| `TTDD_QWENCLOUD_EMBEDDING_MODEL` | Model used by the TTDD `/v1/embeddings` provider route | `text-embedding-v4` |
| `TTDD_QWENCLOUD_IMAGE_MODEL` | Model used by the TTDD `/v1/images/generations` provider route | `qwen-image-3.0-pro` |
| `TTDD_QWENCLOUD_TIMEOUT_SECONDS` | Per-request/resource timeout | `600` |

When configured, `/v1/models` advertises the Cloud model alongside the local
`qwen3.8-flash-next` model. A request that names the configured cloud model is
forwarded even without a hosted tool; a local-model request with a hosted tool
is forwarded with its `model` replaced by the cloud model. `Authorization:
Bearer` is used for OpenAI-compatible calls, and `x-api-key` plus
`anthropic-version` for Anthropic calls. The client's credentials are never
forwarded.

The bridge preserves the request's JSON otherwise, forwards SSE byte-for-byte
(or returns a non-stream JSON/error body), and does not replay the response
through the local model. Streaming and non-streaming are both supported. The
gateway's live URLSession transport is covered by a mock `URLProtocol` test.

### Surface and tool mapping

| Requested tool | Forwarded behavior |
| --- | --- |
| `web_search` (Responses) | `web_search` |
| `web_search` (Anthropic type `web_search`/`web_search_20250305`) | `web_search_20250305` |
| `web_search` (Chat declaration or `enable_search`) | `enable_search: true`; Qwen Cloud decides model support |
| `web_extractor` (Responses) | `web_extractor` |
| `web_fetch` / `web_extractor` (Anthropic) | `web_fetch_20250910`; if `web_search` is absent, the gateway adds the required `web_search_20250305` companion |
| `code_interpreter` (Responses) | `code_interpreter` |
| `code_interpreter` (Chat declaration) | `enable_code_interpreter: true` |
| `t2i_search` / `web_search_image` | `web_search_image` (Responses only) |
| `i2i_search` / `image_search` | `image_search` (Responses only) |
| `pdf_parsing` | accepted as a compatibility marker and removed; Qwen Cloud parses the `input_file`/`document` content supplied in the request |
| `mcp`, `file_search` (Responses) | forwarded as hosted cloud tools |
| `web_extractor`, image search, MCP or `file_search` on Chat | rejected with a specific 400; Qwen Cloud exposes them on Responses or Anthropic |

Qwen Cloud's actual image-search tool names are `web_search_image` and
`image_search` (the `t2i_search`/`i2i_search` labels appear in its catalog
UI). Response items therefore use Qwen Cloud's `web_search_image_call` and
`image_search_call` names. `pdf_parsing` is not a standalone cloud tool type;
PDF parsing happens through the content block (Responses `input_file`,
Anthropic `document`, or Chat `file`).

Qwen Cloud also requires the direct Anthropic caller to put
`x-anthropic-billing-header: cc_entrypoint=cli;` in the system content before
server-side web search/web fetch takes effect. The gateway injects that text
block when it is missing, without duplicating it when the client already sent
it.

With no key, a request that declares a hosted tool returns a 503 naming the
missing configuration instead of falling back to local generation. A configured
cloud model is advertised only while the gateway is enabled. Replies from
cloud model requests are not mirror-stored in TTDD's local Responses store;
`previous_response_id` chains for those replies belong to Qwen Cloud.

## Verification

The focused suite on node1 includes:
- Qwen4 template/tool parser, effort mapping, `preserve_thinking` on Chat,
  Responses and Anthropic, and the existing special-token/Qwen4 tests;
- planner tests for Responses, Chat and Anthropic hosted tools and aliases;
- mocked gateway forwarding (request headers/model substitution, Cloud model
  routing and `/v1/models` advertisement);
- a live `URLSession` delegate test using `URLProtocol` for SSE byte
  forwarding and upstream error body handling.

No live Qwen Cloud request was made: no Qwen Cloud key is configured on the
build node or the MacBook. The final focused run passed **206 tests**
(121 `OpenAIServerTests`, 2 `OpenAIResponseStoreTests`, 27
`OpenAIServiceTransportTests`, 14 `QwenCloudGatewayTests`, 12
`QwenReasoningSplitTests`, 4 `QwenStreamingToolCallParserTests`, 3
`RemoteMediaTests`, 13 `ServeCommandTests`, 9 `ToolCallParserTests` and 1
backend mask test); SwiftLint is clean.

## Limits

- Qwen Cloud built-in tools are provider-managed and cost money; self-hosted
  execution is not emulated. The gateway only works with a valid region-specific
  Qwen Cloud key and network access.
- TTDD's API has no authentication. Enabling a cloud key on the LAN-facing
  server lets any reachable client spend Cloud credits; keep the endpoint
  loopback/SSH-tunnelled or behind an authenticated proxy.
- The local four-node model still does not execute Qwen Cloud tools. Cloud model
  and hosted-tool requests run on Qwen Cloud, not on the cluster.
- Qwen Cloud does not accept every OpenAI/Anthropic hosted tool. Unsupported
  surface combinations are rejected by TTDD or by Qwen Cloud.
- Qwen Cloud's Qwen-series `tool_choice` restrictions (for example required
  choices in thinking mode) remain provider-side limits when a request is
  forwarded.
- Local incremental tool-call argument deltas remain block-boundary events; the
  cloud path forwards Qwen Cloud's own SSE, so it naturally carries the
  provider's event granularity.
- Exact `Qwen4Tokenizer`/tiktoken segmented encoding, 1M-context qualification
  and local Qwen4 weights remain open.
