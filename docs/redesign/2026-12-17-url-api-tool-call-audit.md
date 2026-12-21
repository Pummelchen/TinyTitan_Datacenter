# URL API tool-call robustness audit (2026-12-17)

Trigger: an OpenCode session over TTDD (`/v1/chat/completions`, 69,595-token
prompt) ended with no tool result. The model wrote the Qwen function-call opener
as `<parameter=shell>` instead of `<function=shell>`. TTDD's parser kept the
malformed block as assistant text, OpenCode saw no `tool_calls`, and the session
stopped with `finish: stop`. The session data was intact; the final shell command
never ran.

This audit covers the URL surface that can carry model tool calls, checks that
each surface reaches the same parser and streaming invariants, and records the
regression coverage added for the failure above. It is a robustness audit, not
a new-feature or provider-parity scan.

## URL surface

| URL | Methods | Model output / tools | Tool-call path covered |
| --- | --- | --- | --- |
| `/health`, `/ready` | GET | none | no |
| `/v1/models`, `/v1/models/{id}` | GET | none | no; OpenAI and Anthropic shapes |
| `/v1/completions` | POST | text completion only | no tool definitions on this route |
| `/v1/chat/completions` | POST | Chat tools, streaming and non-streaming | `QwenStreamingToolCallParser` -> `QwenToolCallParser`; route tests below |
| `/v1/chat/completions/{id}/messages` | GET | stored messages | no |
| `/v1/responses` | POST | Responses tools, streaming and non-streaming | same parser; route tests below |
| `/v1/responses/{id}` | GET, DELETE | stored response | no |
| `/v1/responses/{id}/input_items` | GET | stored input items | no |
| `/v1/responses/{id}/cancel` | POST | cancellation | no |
| `/v1/responses/compact` | POST | compaction summary | no generic tool output |
| `/v1/responses/input_tokens` | POST | token counting with tool rendering | no generation |
| `/v1/messages` | POST | Anthropic tools, streaming and non-streaming | same parser; route tests below |
| `/v1/messages/count_tokens` | POST | token counting with tool rendering | no generation |
| `/v1/usage`, `/v1/usage/{id}` | GET | usage ledger | no |
| `/v1/conversations...` | GET, POST, DELETE | Conversations state | no tool delta path |
| `/v1/files...` | GET, POST, DELETE | file storage | no |
| `/v1/vector_stores...` | GET, POST, DELETE | vector store state | no |
| `/v1/images/generations`, `/v1/images/edits`, `/v1/embeddings`, and other Qwen Cloud provider routes | POST | hosted provider routes | handled by the Qwen Cloud gateway, not the local Qwen XML parser |

The generation routes all consume the same `OpenAIClusterRouter` generation path
and the same `QwenToolCallParser`/`QwenStreamingToolCallParser` pair. There is no
endpoint-specific Qwen XML parser that could drift. Paths are routed after the
query string is stripped; POST routes require the exact documented path (no
trailing-slash normalization). Unknown paths/methods return 404 rather than 405.

## Tool-call contract

For a local model response, the route must produce protocol-native tool output:

- Chat Completions: `choices[0].message.tool_calls[]` with
  `function.name`/`function.arguments`, `finish_reason == "tool_calls"`, and no
  raw tool XML in `message.content`.
- Responses: an `output` item of `type == "function_call"` with `name`,
  `arguments`, and `call_id`; streaming emits the function-call item and argument
  deltas.
- Messages: a `content` item of `type == "tool_use"` with `name` and `input`,
  `stop_reason == "tool_use"`; streaming emits `input_json_delta` and a tool-use
  stop reason.

The parser must not emit a completed-looking turn while leaving tool markup in
plain text. It accepts Qwen's XML body form, JSON body form, and the known typo
where the opening function tag was written as `<parameter=NAME>`.

## Findings

### F-01 (high, fixed) malformed function opener leaked as content

The model emitted:

```xml
<tool_call>
<parameter=shell>
<parameter=command>
...
</parameter>
</function>
</tool_call>
```

The strict block parser required `<function=...>` and therefore returned the
whole block as content. This affected all three generation surfaces because they
share the parser. `006718e8` accepts a leading `<parameter=NAME>` when the block
closes with `</function>` and recovers the function name and parameters. Both
non-streaming and streaming parsers are covered.

### F-01b (high, fixed) bare Mistral `NAME{json}` call leaked as content

Trigger: an OpenCode session over `ttdd serve --engine mistral` completed with
`finish: stop` and no tool result. Mistral 5 Nano wrote a declared tool name
directly followed by its JSON arguments with no `<tool_call>` wrapper:

```text
I'll keep the repository read-only.shell{"command": "psql -X ...", "workdir": "...", "timeout": 120000}
```

The parser only inspected `<tool_call>` blocks, so the call stayed answer text,
OpenCode saw no `tool_calls`, and the turn ended.

Both `QwenToolCallParser` and `QwenStreamingToolCallParser` now recover a bare
`NAME{...}` call when `NAME` is a declared tool and the braces hold a complete
JSON object. Streaming holds back partial tool-name suffixes at chunk boundaries
and buffers the argument object until its matching closing brace arrives.
Undeclared, malformed, or unterminated bare syntax remains answer text. Tests
cover both parsers and all six route/delivery combinations
(`ToolCallParserTests` 14, `QwenStreamingToolCallParserTests` 11,
`URLAPIToolCallRecoveryTests` 12: 37 passed).

### F-02 (high, fixed coverage gap) no route-level malformed-output matrix

Existing tests covered the parser directly and valid tool calls through each API,
but not the malformed opener through each URL in both delivery modes. A parser
or route regression could therefore reproduce the OpenCode failure while parser
unit tests still passed.

`URLAPIToolCallRecoveryTests` now exercises six combinations:

- Chat Completions, non-streaming and streaming
- Responses, non-streaming and streaming
- Messages, non-streaming and streaming

Each test asserts protocol-native tool output and no raw `<tool_call>` text.

### F-03 (medium, residual) unrecoverable malformed blocks still become content

`QwenToolCallParser` deliberately preserves a block it cannot decode instead of
dropping bytes. That policy protects ordinary text, but an unrecognized malformed
tool shape can still end a client turn as text. This audit fixes the observed
`<parameter=NAME>` typo and adds route regression coverage; it does not add a
protocol error for arbitrary malformed blocks. A future hardening pass should
choose between:

1. an explicit tool-call protocol error when tools were declared and raw
   `<tool_call>` markup remains after parsing;
2. a warning/telemetry event with the endpoint and surviving markup, without
   changing existing client behavior; or
3. additional recovery rules for specific observed model typos.

Changing content to an error is a client-visible contract change and should be
tested for Chat, Responses, and Messages streaming/non-streaming before adoption.

### F-04 (low, partially resolved) POST paths and method status codes

Known paths with unsupported methods now return 405 and an explanatory code;
the follow-up POST/command inventory and offline brute-force matrix is in
[URL API POST endpoint and command inventory](2026-12-17-url-api-post-command-inventory.md).
Trailing-slash normalization remains intentionally exact and the audited
clients use the documented paths.

## Test evidence

Run on node1 after adding the route tests:

- `URLAPIToolCallRecoveryTests`: **6 passed**
- `ToolCallParserTests`: 10 passed
- `QwenStreamingToolCallParserTests`: 5 passed
- `APIFeaturesTests`: 53 passed
- `OpenAIServerTests`: 121 passed
- Expanded focused suite: **303 tests passed**, 0 failures
- SwiftLint clean

The live deployment for `006718e8` had already been restarted on all four ranks
before this audit; no additional binary change is required for the route tests.

## Guardrails

1. Any new URL surface that can return model tool calls must be added to
   `URLAPIToolCallRecoveryTests` in both streaming and non-streaming modes.
2. Keep the local Qwen parser shared by every route; do not add a per-endpoint
   XML parser.
3. When extending recovery rules, add the exact model fixture to
   `ToolCallParserTests` and to the streaming parser tests before adding it to the
   parser.
4. Decide the F-03 policy before agents depend on malformed-output recovery:
   silently returning markup is the failure mode that broke the OpenCode session.
