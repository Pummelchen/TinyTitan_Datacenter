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

Selected suites passed on node1: `Mistral5NanoAPIEngineTests` (5),
`OpenAIURLServiceParityTests` (6), `ToolCallParserTests` (14),
`QwenStreamingToolCallParserTests` (11), `URLAPIToolCallRecoveryTests` (12),
`ServeCommandTests` (17), `OpenAIServiceTransportTests` (27),
`OpenAIServerTests`, `APIFeaturesTests`, `URLAPIErrorBruteForceTests`.
