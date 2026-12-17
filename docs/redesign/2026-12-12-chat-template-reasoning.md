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

The template also **prefills the assistant turn**, which is the mechanical reason
`enable_thinking` works:

```jinja
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- else %}
        {{- '<think>\n' }}
    {%- endif %}
{%- endif %}
```

With thinking on, the prompt ends `<|im_start|>assistant\n<think>\n`, so the model
writes the scratchpad first and the answer after `</think>`. With thinking off,
the prompt ends with an already-closed empty block and the model answers directly.
`enable_thinking: false` therefore does not merely ask the model to skip thinking —
it removes the opening tag the model would continue.

The reasoning instruction itself is injected **inside the system turn**
(`<|im_start|>system\nReasoning effort is set to xhigh. …\n\n<system text>`), and
only when `enable_thinking` is not false.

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

**The prompt decides the initial state.** Because the chat template prefills
`<think>\n`, a chat completion starts *inside* the scratchpad and contains only
`</think>`. The first live run on the cluster showed the consequence: with the
splitter starting in the preamble, the whole scratchpad plus the answer came back
as `content`, with the `</think>` marker silently consumed. The server now starts
the splitter in the thinking state when the rendered prompt ends with an open
`<think>` (`QwenReasoningSplitter.opensScratchpad`), and in the answer state when
`enable_thinking: false` prefilled a closed block.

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

### Historical tool-call arguments

OpenAI-compatible assistant history carries `function.arguments` as a JSON string.
The Qwen template renders history with `tool_call.arguments|items`; the Jinja
`items` filter returns no pairs for a string, so an unparsed history rendered every
prior tool call with an empty parameter block. In a long OpenCode agent session the
model then saw a growing set of empty-argument examples and began emitting calls
such as `<function=shell></function>`, which OpenCode rejected with
`Invalid arguments for tool "shell": - command: Missing key` and `Arguments
provided: {}`.

`OpenAIChatMessage` now parses each `function.arguments` JSON string into an object
when decoding an assistant message and when constructed programmatically. An
already-decoded object is preserved. Tokenizer coverage verifies that a historical
tool call reaches the template as `<parameter=…>` rather than an empty function.

## Client wiring (OpenCode V2)

The shipped, sanitized provider file is [`configs/opencode/opencode.jsonc`](../../configs/opencode/opencode.jsonc) with install notes in [`configs/opencode/README.md`](../../configs/opencode/README.md); the CLI and the macOS desktop app read the same file through the shared service.

The server's contract only matters if the client sends the right fields. OpenCode's
`@opencode/ai/providers/openai-compatible` package needs three declarations that
its defaults get wrong for this endpoint:

| Setting | Why |
|---|---|
| `compatibility.maxTokensField: "max_tokens"` | The package defaults to `max_completion_tokens` for unknown providers; TTDD reads `max_tokens` and would otherwise treat every request as unbounded (cap 262,144). |
| `compatibility.reasoningField: "reasoning_content"` | The field this server now writes, and the one it can accept back on prior assistant turns. |
| `settings.headerTimeout: false` | TTDD sends SSE headers only after prefill; a 30 K-token prompt at ~50 ms/token exceeds any sane default header timeout. |

`settings.timeout: false` keeps the whole-request bound off (it has no default).

Variants map directly onto the two template knobs, because `body` is merged into
the request as-is:

```jsonc
"variants": [
  { "id": "off",    "body": { "enable_thinking": false } },
  { "id": "low",    "body": { "reasoning_effort": "low" } },
  { "id": "medium", "body": { "reasoning_effort": "medium" } },
  { "id": "xhigh",  "body": { "reasoning_effort": "xhigh" } }
]
```

`capabilities.reasoning` is declared `{"supported": true}` **without** `effort`,
so OpenCode does not synthesize its own variant list on top of these.

The model body sets `{"reasoning_effort": "xhigh"}`, so xhigh is the default for
every request even if the template's own default changes; the `off`/`low`/`medium`
variants override it and are applied last.

`limit` follows the owner's decision: **context 262,144, output 32,768** — the
server's accepted maximum. Only the **32 K** window has a measured zero-swap
qualification at 3,392 slots, so a prompt near the advertised maximum is expected
to page; the limit is a ceiling, not a qualification.

The public model ID is **`qwen3.8-flash-next`**. `qwen3.8-flash-next-hybrid` is
still accepted for existing clients, and responses echo the current ID.

## Verification

Unit and router coverage (`Tests/RuntimeTests/`):

- `QwenReasoningSplitTests` (11 cases) — no-think, think, leading newline, tool-call
  close, unclosed scratchpad, text before the scratchpad, tags split across deltas,
  one-character deltas, empty input, option validation/merge.
- `OpenAIServerTests` (29 cases, all green) — includes chat separating
  `reasoning_content` from `content`; text completions returning the answer only;
  `reasoning_effort`/`enable_thinking` reaching the formatter; `chat_template_kwargs`
  overriding; invalid effort rejected as `400` before rendering; streaming emitting
  reasoning before content.
- `OpenAIServiceTransportTests` (green) — real installed tokenizer: default prompt
  says `xhigh`, `low` says `low` and not `xhigh`, `enable_thinking: false` prefills
  the closed empty block, the ChatML framing is unchanged, and `"max"` throws.

Run on node1 (`swift test -c debug --filter "QwenReasoningSplitTests|OpenAIServerTests|OpenAIServiceTransportTests"`):
`Test Suite 'OpenAIServerTests' passed`, `'OpenAIServiceTransportTests' passed`,
`'QwenReasoningSplitTests' passed`, 0 failures.

Cluster verification (`f63c4e51`, frozen gate exact on the promoted default, 3,392
slots, all four nodes):

| Request | Answer | `reasoning_content` | Model echoed |
|---|---:|---:|---|
| default (`xhigh`) | 64 chars | 237 chars | `qwen3.8-flash-next` |
| `reasoning_effort: low` | 84 | 136 | `qwen3.8-flash-next` |
| `enable_thinking: false` | 85 | none | `qwen3.8-flash-next` |
| legacy model ID | 85 | none | `qwen3.8-flash-next` |

No `<think>` appeared in any answer. Client verification through OpenCode 2.5.1
against the same binary: `#off` → `pong`; `#low` → a one-sentence answer with no
scratchpad; and `--file media_test/photos/03671ed2.jpg` → `House`, so the vision
path survives the rename and the new request fields.

## Serving defaults

The model card's recommended defaults, all enforced:

| Setting | Default | Enforced by |
|---|---|---|
| Reasoning effort | **xhigh** | `reasoning_effort: "xhigh"` on the OpenCode model; the template's own default is also `xhigh` |
| Enable thinking | **true** | `enable_thinking: true`; `false` prefills a closed `<think>\n\n</think>\n\n` turn |
| Preserve thinking | **true** | `preserve_thinking: true` is pinned by the server; prior assistant `reasoning_content` is rendered back inside `<think>…</think>` |
| Context window | **262,144** | `limit.context` on the client; `ServeCommand.maxPromptTokens` and `--context` on the server |
| Temperature | **1.0** | `resolveSampling` default; `0` is greedy, and the sampler scales logits by it |
| Top-p | **0.95** | nucleus filter over the gathered candidate set |
| Top-k | **20** | local top-k per rank before the all-gather |
| Min-p | **0.0** | drop candidates below `min_p × peak`; `0` keeps the whole pool |
| Presence penalty | **0.0** | additive penalty on prompt + generated tokens |
| Repetition penalty | **1.0** | CTRL-style multiplicative penalty on prompt + generated tokens |
| Prefix caching | **enabled** | `TTDD_PREFIX_CACHE != "0"`; `tryRestorePrefixCache` reuses the longest matching prefix when there is no media, no MTP draft, no constrained decoding, and ≥2 prompt tokens |

Sampling is real as of `1ddb5efb` / `4852a6c3`: the vocabulary is sharded, so each
rank contributes its local top-k, the ring all-gathers them, and every rank
applies the same temperature/nucleus/min-p filter, the same penalties and the same
seeded draw. See
[the sampler design](2026-12-12-sampling.md). Temperature `0` keeps the exact
argmax path that the reference gate and every benchmark measure.

## Limits

- Reasoning is not surfaced on `/v1/responses` or `/v1/messages`.
- `enable_thinking` is a prompt-level switch; a model that opens a scratchpad
  despite it is still split correctly, so output stays clean either way.
- The splitter assumes the `response_template` markers. If a future package changes
  the tag convention, `QwenReasoningSplitTests` is where that shows up.
