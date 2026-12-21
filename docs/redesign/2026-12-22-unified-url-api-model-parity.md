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

Model-backend limits are unchanged: Mistral serving does not implement token
logprobs or XGrammar token masking; structured outputs and forced tool choice
use instructions plus response validation rather than token-level grammar
constraints. Those limits are inside the generation backend, not separate URL
surface implementations.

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

Selected suites passed on node1: `OpenAIURLServiceParityTests` (6),
`ToolCallParserTests` (14), `QwenStreamingToolCallParserTests` (11),
`URLAPIToolCallRecoveryTests` (12), `ServeCommandTests` (17),
`OpenAIServerTests`, `APIFeaturesTests`, `URLAPIErrorBruteForceTests`.
