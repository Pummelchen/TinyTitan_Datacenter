# Chat template variables and the reasoning channel (2026-12-12)

Status: **implemented, gated on the four-node cluster** (see *Verification*). This
document records what Qwen 3.8 Flash Next actually ships for chat templating, what
TTDD previously ignored, and the contract the server now implements.

## What upstream ships

`Qwen/Qwen3.8-Flash-Next` (public, not gated, last modified 2026-11-07) publishes
four tokenizer files:

```
chat_template.jinja      9,004 bytes   sha256 af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375
tokenizer.json
tokenizer_config.json
generation_config.json
```

The template is **not** a `chat_template` field inside `tokenizer_config.json` — a
loader that reads only that field finds nothing. The installed tree carries the
standalone file byte-identically (`tools/prepare_qwen38.py` copies it), and
`QwenRawTokenizer.init` reads `tokenizer/chat_template.jinja` from disk.

`tokenizer_config.json` additionally carries a **`response_template`** block. It is
a parser descriptor, not the prompt template:

```json
{
  "start_anchor": "<|im_start|>assistant\n",
  "fields": {
    "reasoning_content": { "open": "<think>", "close_pattern": "</think>|(?=<tool_call>)" },
    "tool_calls": { "open_pattern": "<tool_call>\\s*<function=(?P<name>[^>\\n]+)>", ... },
    "content": { "close": ["<|im_end|>", "<|endoftext|>"] }
  }
}
```

Three consequences TTDD had to honour:

1. **Thinking is on by default and at `xhigh`.** The template begins
   `{%- if enable_thinking is undefined or enable_thinking is true %}` and then
   `reasoning_effort|default('xhigh')`, raising for anything outside
   `xhigh`/`medium`/`low`.
2. **`<think>` and `</think>` are ordinary tokens** (248068/248069,
   `"special": false`), so a bare `/v1/completions` prompt gets a scratchpad the
   model opens itself — exactly what was returned as answer text.
3. **A tool call also ends the scratchpad** (`close_pattern` is
   `</think>|(?=<tool_call>)`), so splitting on `</think>` alone is wrong.

## What was wrong before

- `formatChatPrompt` passed no template variables, so every request silently got
  `enable_thinking=true, reasoning_effort=xhigh` with no way to change it.
- The completion text was returned verbatim. A 7,333-token canonical-prompt answer
  began with a 717-byte `<think>` outline, and `/v1/completions`,
  `/v1/responses`, and `/v1/messages` all leaked it into their text field.

## Implementation

### `Sources/Runtime/QwenReasoningSplit.swift` (new)

`QwenReasoningSplitter` is the single decoder for the convention. It is a pure
value type with no I/O, fed deltas in order:

- states `preamble → thinking → answering`;
- holds back a tail that could be a partial tag (`<thi…`, `</thi…`, `<tool_…`), so
  tags split across decode chunks decode correctly;
- `<tool_call>` closes the scratchpad but stays in the answer (upstream lookahead);
- newlines after `</think>` are trimmed, spaces are not (code can be indented);
- a whitespace-only preamble is dropped, so `"\n<think>"` does not leak a newline.

`QwenReasoningSplitter.split(text)` is the one-shot form used by non-streaming paths.

### `Sources/Runtime/QwenRawTokenizer.swift`

- `ChatTemplateOptions` (`enableThinking`, `reasoningEffort`, `extra`),
  `ChatTemplateValue` (string/bool/int/double), and
  `formatChatPrompt(messages:options:)` which passes them as
  `additionalContext` to `applyChatTemplate`. The default argument keeps existing
  call sites (pipeline serving) unchanged.
- `reasoningEffort` is validated in `additionalContext()` before rendering, so a
  bad value is a `400` with a readable message instead of a Jinja raise:
  `QwenRawTokenizerError.unsupportedReasoningEffort`.

### Endpoints (`Sources/CLI/OpenAIServer.swift`, `ProtocolAdapters.swift`)

`POST /v1/chat/completions` accepts:

```json
{"reasoning_effort": "xhigh|medium|low", "enable_thinking": false,
 "chat_template_kwargs": {"enable_thinking": true, "any_other_var": 3}}
```

`chat_template_kwargs` entries win over the top-level fields, matching vLLM.
Unknown keys are passed to the template verbatim.

| Endpoint | Answer | Scratchpad |
|---|---|---|
| `/v1/chat/completions` | `message.content` | `message.reasoning_content` (omitted when empty) |
| `/v1/chat/completions` (stream) | `delta.content` | `delta.reasoning_content`, emitted before the answer |
| `/v1/completions` | `choices[].text` | `choices[].reasoning_content` (omitted when empty) |
| `/v1/completions` (stream) | `choices[].text` | not streamed |
| `/v1/responses` | `output[].content[].text` | dropped |
| `/v1/messages` (Anthropic) | `content[].text` | dropped |

`/v1/models` now advertises `capabilities.reasoning = true`.

The Responses and Anthropic adapters drop the scratchpad deliberately: neither has
an uncontroversial field for it (Anthropic thinking blocks expect a `signature`),
and both previously returned it inline. Surfacing it there is a separate decision.

## Verification

Unit and router coverage (`Tests/RuntimeTests/`):

- `QwenReasoningSplitTests` — no-think, think, leading newline, tool-call close,
  unclosed scratchpad, text before the scratchpad, tags split across deltas,
  one-character deltas, empty input, option validation/merge.
- `OpenAIServerTests` — chat separates `reasoning_content` from `content`; text
  completions return the answer only; `reasoning_effort`/`enable_thinking` reach
  the formatter; `chat_template_kwargs` override; invalid effort is `400` before
  rendering; streaming emits reasoning before content.
- `OpenAIServiceTransportTests` — real installed tokenizer: default prompt says
  `xhigh`, `low` says `low` and not `xhigh`, `enable_thinking: false` omits the
  instruction, the ChatML framing is unchanged, and `"max"` throws.

Cluster verification and the recorded prompt run are appended below once the gate
completes.

## Limits

- Reasoning is not surfaced on `/v1/responses` or `/v1/messages`.
- `enable_thinking` is a prompt-level switch; a model that opens a scratchpad
  despite it is still split correctly, so output stays clean either way.
- The splitter assumes the `response_template` markers. If a future package changes
  the tag convention, `QwenReasoningSplitTests` is where that shows up.
