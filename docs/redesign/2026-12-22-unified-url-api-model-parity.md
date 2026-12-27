# Unified URL API path and Mistral 5 Nano parity (2026-12-22)

## Audit

`ttdd serve` and `ttdd serve --engine mistral` already shared
`OpenAIClusterRouter` and `OpenAIHTTPServer`, but each command constructed and
configured its own router. The Mistral path therefore missed several router
hooks wired for Qwen and had one prompt-breaking bug:

- **Forced `tool_choice` corrupted Mistral prompts.** Handlers appended
  `ToolChoicePlan.toolCallPrefill` (the Qwen XML opener
  `<tool_call>\n<function=...>\n`) directly to the rendered prompt. Mistral's
  rendered prompt is `MISTRAL_CHAT_WIRE_V1:<base64 JSON>`, so the appended XML
  made the base64 payload undecodable.
- Mistral did not get the shared prompt-cache hooks, hosted-tool/Qwen Cloud
  gateway setup, or exact tokenizer hooks through a common factory.
- Token counting worked because Mistral set `countPromptTokens`, but
  `tokenizePrompt` and the prompt-cache policy switch were not wired.

## Changes

- Added `Sources/CLI/OpenAIURLService.swift`:
  - `OpenAIURLModelAdapter` carries only model-specific hooks (prompt formatter,
    sampling, generation, optional tokenizer/constraint/cache hooks, tool-call
    prefill policy).
  - `OpenAIURLService.makeRouter` / `makeServer` is the single construction path
    for the URL API router and HTTP server. Both `ServeCommand` (Qwen) and
    `Mistral5NanoServeCommand` use it. It wires the usage ledger, tokenizer
    hooks, prompt-cache hooks, model-aware tool prefill, model metrics and the
    optional Qwen Cloud gateway for every served model.
- Added a model-aware `toolCallPrefill` hook on `OpenAIClusterRouter`
  (defaulting to the existing Qwen XML prefill). Chat Completions, Responses,
  Anthropic Messages and token-count handlers now resolve the prefill through
  this hook. The Mistral 5 Nano adapter returns `nil`, so its base64 chat wire
  stays intact; the tool-choice instruction plus post-generation validation
  enforce required/specific calls.
- Wired Mistral's exact tokenizer into `tokenizePrompt` and
  `countPromptTokens`, and propagated `prompt_cache_options` /
  `cache_control` enable/disable through the Mistral serve request header
  (`allowPrefixCache`) so all four ranks make the same prefix-cache decision.
- Mistral now receives the same optional Qwen Cloud gateway configuration as
  Qwen, so hosted-tool and cloud-model routes behave identically.

All URL routing, request validation, tool catalogues, response schemas, SSE
encoders, stored responses, conversations, files, vector stores and usage
accounting remain in the shared `OpenAIClusterRouter`/`OpenAIHTTPServer`.

## Mistral backend parity (token masking, grammar, logprobs)

- `Mistral5NanoTokenizer.grammarVocabulary(size:)` exposes the Tekken raw-byte
  vocabulary in XGrammar's byte-level alphabet, with literal special-token
  markers and unused-ID placeholders.
- `XGrammarConstraintEngine` accepts the Mistral tokenizer and a
  `XGrammarToolCallFormat.mistralJSON` format. Structured outputs compile JSON
  Schema grammars; forced tool choice compiles a full
  `<tool_call>{"name": ..., "arguments": ...}</tool_call>` grammar with the
  `arguments` object constrained by the tool schema.
- Mistral's chat wire (`MistralServeChatPayload.assistantPrefill`) carries the
  forced `<tool_call>\n` prefill inside the base64 prompt payload; `tokenizePrompt`
  appends its token IDs after the rendered turn, so forced calls remain
  token-level constrained without corrupting the prompt wire.
- `NanoDistributedBackend` now has `beginTokenMasking(active:source:)`. Rank 0
  obtains the grammar bitmask from `PreparedTokenConstraint` and broadcasts it
  over the TB4 ring (`0xFB` layer); all ranks mask their logits before sampling,
  and rank 0 advances the grammar state with the chosen token. Constrained
  requests and logprob requests use the full-vocabulary gather path; ordinary
  requests keep the fast ring argmax/min-p samplers.
- Logprobs are captured from the masked full-vocabulary logits on rank 0
  (`Mistral5NanoSampler.logprobs`) and surfaced as `OpenAIGeneratedDelta`
  logprob data and `OpenAIGenerationResult.tokenLogprobs`, matching the Qwen
  path. Sampling capture flags and constraint activation are propagated to all
  four ranks through the serve control header.

## Mistral 1M context, reasoning effort and multimodal inputs

- **1M context window.** `ServeOptions.parse` no longer caps `--max-context`
  at the Qwen 262,144-token limit before the engine is known. For `--engine
  mistral` the default and maximum are `Mistral5NanoModelGeometry.contextLength`
  (1,048,576). Qwen keeps its 262,144 default/cap. The session-state and
  distributed-backend initializer defaults use the same geometry constant, so
  `run-mistral` and direct backend construction also default to 1M. The Mistral
  serve path already used the SSD-backed `NanoSparseKVStore` hot ring plus
  growable BF16 indexer keys, so the 1M window adds no fixed KV-RAM growth:
  sparse rows spill to per-block SSD files and the indexer-key buffers grow only
  as tokens are processed. The router capability and `OpenAIURLModelAdapter`
  context window report the resolved limit.
- **Tunable reasoning effort.** Mistral's chat template accepts its native
  `low`, `high` and `max` ladder (plus `medium`/`xhigh` compatibility aliases);
  the shared router validation rejected `max` for every model. The router now
  carries a per-adapter `supportedReasoningEfforts` list, and the Mistral adapter
  sets `["low", "medium", "high", "max", "xhigh"]`. When reasoning effort is
  omitted, TTDD defaults to `max`, the highest native Nano mode. Explicit
  `high` and compatibility `medium` requests continue to map to `high`;
  `max` and `xhigh` map to `max`, and thinking-off continues to map to `low`.
  The resolved value is encoded into `MistralServeChatPayload.reasoningEffort`
  and the `[MODEL_SETTINGS]` block for Chat Completions, Responses and
  Anthropic Messages.
- **Multimodal URL API (image, PDF, video -> text).**
  `Mistral5NanoVisionEncoder` implements the Pixtral vision tower (patch
  convolution, RMSNorm, 30 pre-norm transformer layers, SwiGLU MLP, axial 2D
  RoPE with the original Mistral adjacent-pair complex layout) and the NemoChonk
  multimodal projector (`pre_mm_projector_norm` -> 2x2 `patch_merger` ->
  `vision_language_adapter.w_in` -> tanh-approximate GELU -> `w_out`). It reads
  a complete BF16 vision sidecar from
  `<packages>/vision/vision_weights.safetensors`; `tools/extract_mistral5nano_vision.py`
  extracts those 276 tensors from the official consolidated checkpoint. PDFs are
  rendered per page and videos are sampled into frames by the shared Runtime
  helpers. Media markers in user content are replaced with Pixtral's expanded
  grid tokens (`[IMG] * width + [IMG_BREAK]` rows, final `[IMG_END]`), and the
  3072-wide image rows are injected at each `[IMG]` position (token id 10)
  during prefill: rank 0 writes the row, workers contribute zero, and the ring
  all-reduce distributes the embedding to the text model. Media requests bypass
  the prefix cache and routing advertises vision/video/pdf when the sidecar is
  present. `promptFormatterHandlesAttachments` lets the Mistral wire consume
  the attachments directly instead of appending Qwen vision markers.

## Verification

New `Tests/RuntimeTests/OpenAIURLServiceParityTests.swift` exercises a
Mistral-backed router built by the unified factory:

- forced `tool_choice` keeps `MISTRAL_CHAT_WIRE_V1:<base64>` decodable and
  recovers a bare `shell{...}` call;
- Chat Completions (stream/non-stream), Responses API and Anthropic Messages
  (stream/non-stream) recover tool calls with the Mistral model ID;
- `/v1/messages/count_tokens`, `/v1/responses/input_tokens`, and `/v1/models`
  honor the Mistral tokenizer/count hooks and model identity;
- factory wiring for prompt-cache/constraint hooks and the default Qwen XML
  tool-call prefill remains intact.

Backend tests in `Mistral5NanoAPIEngineTests` cover byte-level grammar
vocabulary, XGrammar JSON Schema masking, Mistral JSON tool-call grammar with
prefill, chat-wire prefill tokenization, and mask/logprob helpers.

Default regression coverage includes `testMistralDefaultReasoningEffortIsMaxAndExplicitEffortsRemainStable`,
`testMistralContextDefaultsTo1MAndReasoningEffortLimits`,
`testNanoSessionStateDefaultsToOneMillionContext`, and the real-Tekken tokenizer
round-trip. Focused node1 runs of these tests and the explicit-effort parity/
transcript tests passed with zero swap-out delta. No full-suite or distributed
inference run was performed for this defaults change.

The Mistral vision tower was parity-checked against a NumPy implementation of
the official Pixtral/NemoChonk weights (SiLU SwiGLU, adjacent-pair axial 2D
RoPE, pre-projector RMSNorm, 2x2 patch merger and tanh-approximate GELU adapter)
on fixed 28x28 and 56x28 images: max absolute difference was 1.5e-6 over both
grids.

Selected suites passed on node1 against the final tree (256 tests):
`Mistral5NanoAPIEngineTests` (7), `OpenAIURLServiceParityTests` (7),
`ServeCommandTests` (17), `OpenAIServerTests` (122),
`OpenAIServiceTransportTests` (27), `URLAPIToolCallRecoveryTests` (12),
`URLAPIErrorBruteForceTests` (7), `APIFeaturesTests` (53),
`VisionWeightStoreTests` (4).

## OpenCode URL API Hardening (2026-12-23)

Audit of a 76k-context OpenCode `FXAI 1` session identified and hardened six
tool-call and timeout failure modes across OpenAI (`/v1/chat/completions`,
`/v1/responses`) and Anthropic (`/v1/messages`):

1. **Bracketless tool-call wrappers (`tool_call{...}`, `function_call{...}`,
   `tool_calls[...]`).** When Mistral 5 Nano emits prose immediately followed by
   a bracketless JSON wrapper (e.g.
   `...found in the wiki.tool_call{"name":"execute","arguments":{...}}`), both
   `QwenToolCallParser` and `QwenStreamingToolCallParser` now recover the call
   (requiring `name` to match a declared tool in `tools`) instead of streaming
   raw JSON as plain text with `finish_reason: "stop"` / `stop_reason: "end_turn"`.
   `QwenReasoningSplitter` also terminates an unclosed `<think>` scratchpad on
   bare wrapper openers.
2. **Inline backtick-span protection across streaming chunk boundaries.**
   `QwenToolCallParser.isToolCallOpener` and `isBareWrapperOpener` inspect the
   current line's backtick parity so code-quoted mentions such as
   `` `<tool_call>{"name":"f"}</tool_call>` `` inside `<think>` never split
   reasoning into `content` even when `<tool_call>` arrives at the start of a
   new token delta.
3. **Unclosed `<tool_call>{...}` at EOS.** When the model emits a complete,
   balanced JSON tool-call payload after `<tool_call>` and hits `</s>` without a
   closing `</tool_call>`, both batch and streaming parsers recover the
   `ParsedToolCall` instead of dumping `<tool_call>{...}` into text.
4. **Mistral Tekken special tool tokens (`[TOOL_CALLS]` = 9, `[ARGS]` = 32,
   `[CALL_ID]` = 33).** `Mistral5NanoServeCommand.decodeGeneratedForRouter`
   translates native Tekken `[TOOL_CALLS]name([CALL_ID]id)?[ARGS]{...}` and
   `[TOOL_CALLS][{...}]` sequences into canonical `<tool_call>...</tool_call>`
   blocks while holding partial `[TOOL_CALLS]name` prefixes back during
   incremental streaming so `MistralServeStreamEmitter` stays strictly
   prefix-monotonic.
5. **Immediate SSE header flush + protocol-native heartbeats + sliding read
   deadline.** Streaming requests on `/v1/chat/completions` (including buffered
   `tool_choice` / structured-output / custom-grammar streams), `/v1/responses`,
   and `/v1/messages` (including compaction and server-side tool-search loops)
   flush `200 OK` `text/event-stream` headers and arm `OpenAISSEKeepaliveWriter`
   *before* waiting on `sessionLock`, 76k-1M prompt tokenization, or generation.
   Once `message_start` is sent on `/v1/messages`, quiet intervals emit
   Anthropic's spec-native `event: ping\ndata: {"type":"ping"}\n\n` frame.
   `OpenAIHTTPServer.readRequest` refreshes its 30 s deadline on every socket
   read progress (64 KiB buffer + `SO_KEEPALIVE` + `TCP_NODELAY`), and post-stream
   validation errors emit structured SSE error frames instead of silently
   dropping raw JSON responses.
6. **Long-context watchdog tolerance.** `ttdd-watchdog.sh` raises
   `STALL_SECONDS` default from `180` to `600` (and `METRICS_STALE_SECONDS` to
   `45`) so uncached >76k-token prefill passes are never killed mid-flight.


### Release verification (2026-12-23)

Release `dcc6afae` (native M2 arm64, `-O`, `-target-cpu apple-m2`, `TB4NetC -O2`, SHA-256 `1a7af4b45648c58c5843...`) was deployed atomically to `bin/ttdd` and `mistral-run/ttdd` on `node1`–`node4`, and `com.pummelchen.tinytitan-watchdog` restarted all four ranks. `/v1/models` returned HTTP 200. Live smoke verification passed:

- OpenAI `POST /v1/chat/completions` with a forced `ping` tool returned `finish_reason: "tool_calls"`, `tool_calls[0].function.name = "ping"`, arguments `{"value":"hello"}` (12.6 s cold).
- Anthropic `POST /v1/messages` with tool choice `ping` returned HTTP 200 with `stop_reason: "tool_use"` and `tool_use` input `{"value":"hello"}` (8.2 s cold).
- OpenAI streaming returned `text/event-stream` with an immediate `: ttdd-keepalive` frame (3 ms) and terminated with `data: [DONE]`.
- Preserved emergency fallback `ttdd-test` remains untouched (SHA-256 `8f350c8b...`, commit `83eece9e`); `start-ttdd-test.sh` was added to the `node1` TTDD root for explicit user-initiated emergency launch. Automatic promotion to `ttdd-test` is forbidden (see `AGENTS.md`).
