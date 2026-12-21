# Distributed grammar-constrained decoding (2026-12-16)

Status: implemented in source and verified with source-level tests on node1. The
running TTDD deployment was not rebuilt, reloaded or restarted; the last
deployed binary remains `81cb7dd0`. This document records the constraint path,
the streaming changes, and the remaining limits. It is not a model-quality or
throughput qualification.

## What changed

TTDD previously had three gaps:

- structured output was prompt-described, extracted, and validated after
  generation instead of token-constrained;
- forced `tool_choice` was enforced by an assistant prefill and a post-check,
  not by a grammar; and
- Responses and Anthropic SSE emitted reasoning/text during generation, but
  complete tool-call items were still assembled and replayed at the end.

The server now compiles a grammar on rank 0 with
[`swift-xgrammar` 0.1.1](https://github.com/mattt/swift-xgrammar) (vendored
XGrammar 0.1.31), distributes one full-vocabulary allowed-token bitmask per
generated token, and enforces that mask inside the existing four-rank sampler.
Responses and Anthropic tool items are emitted at the streaming parser's
complete-block boundary while generation is still running.

## Rank-0 grammar and distributed mask

- `Sources/CLI/TokenConstraints.swift` owns `XGrammarConstraintEngine`, the
  JSON-schema and Qwen-XML structural-tag grammars, `PreparedTokenConstraint`,
  and the synchronous matcher façade.
- The engine is created once at rank-0 startup. A request is compiled and
  matched with Qwen's real vocabulary (`248,320` tokens); the grammar vocabulary
  is derived from the loaded `QwenRawTokenizer`, and the configured stop token
  IDs are passed to the matcher.
- A bitmask is `(vocab + 31) / 32` `UInt32` words, currently 7,760 words /
  31,040 bytes. Rank 0 calls `nextTokenMask()`; the words travel as the raw FP32
  bit patterns over the existing broadcast. Every rank receives the mask and
  masks its local shard **before** local top-k. The candidate all-gather and
  deterministic pick then remain shared, so all four ranks choose the same
  token.
- Rank 0 advances the grammar with the chosen token after the distributed
  decision. A shard with no allowed token contributes one `-inf` placeholder so
  the fixed-width all-gather stays valid; if the mask allows nothing anywhere,
  all ranks fail collectively instead of hanging.
- The worker-side control frame is kind `3` (`ServeCommand.encodeConstraintFrame`).
  The root sends it before the sampling/prompt frames on every attempt; workers
  store `constraintActive`, call `beginTokenMasking`, and clear it after the
  request. The mask source is recreated for each retry.
- Constrained requests force `skipNonTerminalPrefillDecisions`, disable MTP,
  prompt lookup and the prefix cache, and pass `effectiveMTPDraftK = 0`. The
  prefill still produces exactly one final token decision; that decision and
  every decode token go through `sampledDecision`.
- If rank 0 cannot construct the grammar engine, the router advertises
  `supportsTokenConstraints = false` and a request that asks for a constraint
  fails rather than silently generating unconstrained text.

## Structured outputs

Chat `response_format`, Responses `text.format`, and Anthropic
`output_config.format` now compile a JSON grammar for `json_object` and
`json_schema`. The request's strictness is passed to XGrammar; the previous
system instruction, extraction and schema validator remain as a second,
authoritative check. Thinking is disabled when a structured grammar is armed,
because the grammar has to start at the first generated token.

When structured output is combined with automatic tool choice, the grammar is
the union of the JSON value and the allowed Qwen tool calls. The model may
still choose a tool or the final JSON value, but both arms are token-constrained.
Tools with custom regex grammars are exposed to the grammar as their
function-call wrapper; their custom input regex is still checked after
generation (Lark grammars remain prompt-described only).

Before crossing XGrammar's C++ converter, TTDD rejects the malformed schema
shapes that are known to abort the process (boolean `false` subschemas,
non-object `properties`, malformed type/combinator arrays, and similar). This
is a safety preflight, not a complete JSON Schema meta-validator.

## Forced and allowed tool choice

For a named tool, `tool_choice: "required"`, or required `allowed_tools`, the
assistant prefill is now the prefix of a compiled Qwen-XML structural tag:

```
<tool_call>\n<function=NAME>\n
```

or the shared prefix

```
<tool_call>\n<function=
```

for a required choice among several tools. XGrammar's `qwen_xml_parameter`
format constrains the `<parameter=...>` bodies to the tool's object schema; the
suffix enforces `</function></tool_call>`. A tool with no named properties
(or no parameter-bearing schema) uses a prefix + suffix grammar without the
empty `qwen_xml_parameter` conversion. That edge case previously aborted
XGrammar's EBNF parser; it is now covered by a test.

Forced and allowed tool grammars allow one through the requested call limit
(`parallel_tool_calls: false`, Responses `max_tool_calls`, or an explicit
limit). Without an explicit limit they allow up to **8** parallel calls; the
hard cap is **32**. This finite union is the grammar's bound for an API that
has no natural maximum number of parallel tool calls.

The prefill is still fed into the streaming tool parser and the post-generation
checks still validate the actual returned calls. The difference is that the
model cannot emit a non-allowed name, a malformed parameter body, or a
non-call token at the constrained positions.

## Live Responses and Anthropic SSE

- **Responses:** reasoning and text deltas are live. A complete tool call is
  emitted during generation as
  `response.output_item.added` / argument deltas / `response.output_item.done`,
  with stable item IDs also used by the final response. The final `output` array
  is ordered by the actual SSE output indices, so message, reasoning, and
  tool-call items keep the order the client saw.
- **Anthropic:** thinking, text, and complete tool-use blocks are emitted live.
  A tool block first closes any open thinking/text block, which keeps the
  Anthropic content-block sequence valid; later text starts a new block.
  `message_delta` carries the stop reason and usage after the blocks finish.
- Structured/forced streams use the live path only when rank 0 actually has the
  grammar engine. Without it they fall back to the buffered path and validation.
  Text from a structured response is not canonicalized after it has streamed;
  non-streaming responses still return canonical JSON.
- Tool-call SSE events are emitted at the parser's complete-block boundary, not
  as per-token partial XML. This removes the post-generation replay while
  keeping the wire items complete and schema-typed.

## Verification

Focused tests run on node1 (source install, no deployment change):

```
swift test --filter "OpenAIServerTests|OpenAIResponseStoreTests|OpenAIServiceTransportTests|QwenReasoningSplitTests|RemoteMediaTests|ToolCallParserTests|QwenStreamingToolCallParserTests|ServeCommandTests|DistributedBackendTests/testTokenMaskConstrainsLocalShardAndAdvancesRootGrammar"
```

They cover the XGrammar JSON-schema and Qwen-tool grammars, no-parameter tools,
forced prefix acceptance, structured/tool union, multi-call union, local-shard
masking and root grammar advancement, the kind-3 control frame, and live
tool-call/text streaming for both Responses and Anthropic. The final focused
run passed **190 tests**. Additional
source-level probes with the installed Qwen tokenizer exercised the real
248,320-token grammar path for structured JSON, forced multi-tool prefill
(including a no-parameter tool), two parallel calls, and structured plus tool
union; those temporary probes were removed after the checks.

This is not a model-dependent generation qualification. No request has been
served by the upgraded engine on the live cluster in this change.

## Remaining limits

- XGrammar's JSON-schema grammar is stricter than the earlier prompt path but
  does not implement every keyword that TTDD's validator understands (for
  example `not`); the validator remains the final authority, and a schema
  feature ignored by the grammar can still fail validation after generation.
- Custom regex tool grammars are not compiled into the distributed mask.
- Hosted/built-in tools remain unsupported.
- Partial per-token argument XML is not streamed; a tool item appears when the
  complete call block arrives.
- Parallel-call grammars are finite: default 8, hard 32.
