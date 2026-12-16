# Qwen 4 35B tooling and TTDD compatibility (2026-12-16)

Research sources (accessed 2026-12-16):

- [Qwen4-35B-A3B model card](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Qwen4 tokenizer protocol](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md)
- [`tokenizer-compat/chat_template.jinja`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer-compat/chat_template.jinja)
- [QwenCloud Qwen4-35B-A3B overview](https://www.qwencloud.com/models/qwen4-35b-a3b)
- [QwenCloud function calling](https://docs.qwencloud.com/developer-guides/tool-calling/function-calling)
- [QwenCloud Responses API](https://docs.qwencloud.com/api-reference/chat/openai-responses)
- [QwenCloud built-in tools: web search](https://docs.qwencloud.com/developer-guides/tool-calling/web-search), [web extractor](https://docs.qwencloud.com/developer-guides/tool-calling/web-scraping), [code interpreter](https://docs.qwencloud.com/developer-guides/tool-calling/code-interpreter), [image search](https://docs.qwencloud.com/developer-guides/tool-calling/image-search), [PDF understanding](https://docs.qwencloud.com/developer-guides/tool-calling/pdf-understanding)
- [QwenCloud thinking controls](https://docs.qwencloud.com/developer-guides/text-generation/thinking)
- [Welcome Qwen 4](https://huggingface.co/blog/qwen4)

## What changed in Qwen 4 for tooling

Qwen4-35B-A3B is the December 2026 open-weight release of the Qwen4 family. It is a 35B-total / ~3B-active MoE with native text, image and video input and a 1M-token context. The model card gives 131,072 tokens for the final response and 262,144 for reasoning within that context.

1. **New chat encoding protocol.** Qwen 4 ships a `Qwen4Tokenizer` and a reference Python chat encoder. `<think>`, `</think>`, `<tool_call>` and `</tool_call>` are now special tokens; the older `<tool_response>`/`</tool_response>` tokens remain in the vocabulary but are no longer used. The reference encoder tokenizes scaffolding with special tokens enabled and message/tool data with them disabled, which prevents user text from creating control tokens. A Jinja template is supplied in `tokenizer-compat/` for runtimes that still use chat templates.
2. **Tool result role and ordering.** Tool results are ordinary `role: "tool"` messages rendered as `<|im_start|>tool\n...`. The legacy user-turn `<tool_response>` wrapper is gone. The template reorders consecutive text-only tool results to the preceding assistant's `tool_calls` order when every explicit `tool_call_id` resolves; ambiguous or media runs keep input order. `developer` messages are normalized to `system`.
3. **Reasoning controls.** `reasoning_effort` now takes `xhigh`, `high`, `low` and `off`, with `high` as the default. `enable_thinking=false` is equivalent to `off`; `preserve_thinking` defaults to true. Qwen 3.8 had `xhigh`/`medium`/`low` and defaulted to `xhigh`, so `high` was not a native Qwen 3.8 effort and `medium` is not a native Qwen 4 effort.
4. **Tool-call wire shape.** The model-facing call syntax is still the XML form:
   `<tool_call>\n<function=name>\n<parameter=key>\nvalue\n</parameter>\n</function>\n</tool_call>`.
   Typed arguments are obtained from the same tool schemas used for generation. Qwen Cloud's OpenAI-compatible API returns the usual `tool_calls`/`function` objects, and the Responses API uses flat tool definitions and `function_call`/`function_call_output` items.
5. **Thinking and tool choice.** Qwen Cloud documents that Qwen series models do not support `tool_choice: "required"` natively. Thinking mode supports only `"auto"` or `"none"`; forcing a specific tool requires thinking to be disabled. `parallel_tool_calls` defaults to true. Streaming function calls send the function name first and argument deltas afterwards.
6. **Hosted built-in tools.** The Qwen Cloud model page advertises `web_search`, `web_extractor`, `t2i_search`/`web_search_image`, `i2i_search`/`image_search`, `code_interpreter` and PDF understanding, plus MCP/file-search connectivity. These are Qwen Cloud service integrations rather than capabilities carried by the open weights. TTDD's local server still does not inherit them, but an opt-in Qwen Cloud gateway now forwards requests that use these tools or the cloud model; see [Qwen4 cloud tools and the opt-in Qwen Cloud gateway](2026-12-17-qwen4-cloud-tools-gateway.md).
7. **Context and output limits.** Qwen 4 natively supports a 1M context, 131,072 final-output tokens and 262,144 reasoning tokens in the model card's recommendation. TTDD's current runtime limits remain 262,144 prompt/generation tokens until the cluster's cache and model package are qualified for longer contexts.

## TTDD changes

The compatibility changes live in the existing OpenAI/Anthropic serving path and do not deploy or reload the running cluster:

- `QwenRawTokenizer` resolves a conventional tokenizer from `tokenizer-compat/` (and the usual `tokenizer/` packaging) when the repository root only carries the Python Qwen4 tokenizer, and reads `chat_template.jinja` or the embedded `tokenizer_config` template.
- Qwen 4's compat template uses the Jinja identifier `call`, which Swift's Jinja parser reserves as a keyword. TTDD renames that code identifier to `toolCall` while loading the template; the rendered prompt is unchanged. The vendored official template is a regression fixture.
- The incremental detokenizer now decodes generated special tokens and removes only non-protocol control tokens. This preserves Qwen 4's special `<think>`/`<tool_call>` markers while still suppressing `<|im_start|>`, `<|im_end|>`, vision/audio/FIM controls and legacy `<tool_response>` tokens. Without this, `skipSpecialTokens: true` would erase the markers the reasoning splitter and tool parser need.
- `developer` messages are accepted on the Chat surface and normalized to `system`; assistant history accepts both `reasoning_content` and Qwen 4's `reasoning` alias.
- `reasoning_effort` accepts the union of both template families and resolves the installed template's spelling: `high` becomes `xhigh` for Qwen 3.8, while `medium` becomes `high` for Qwen 4. The Anthropic/Responses effort mapping now preserves `high` for Qwen 4, maps `max` to `xhigh` and `minimal` to `low`. An explicit `enable_thinking` still wins by omitting the conflicting effort value.
- `preserve_thinking` is a first-class top-level request field on Chat, Responses and Anthropic (defaulting to true), in addition to `chat_template_kwargs`.
- Tool results are reordered at the message layer to the preceding assistant call order when explicit `tool_call_id`s resolve. Doing this before attachment collection keeps media markers aligned with their attachments; the Qwen 4 template's own ordering then sees an already-ordered text run.
- The existing Python-style tool parser and schema-typed argument conversion already accepted Qwen 4's XML form; tests now cover Qwen 4 special-token tool calls end-to-end and the official template's tools, reasoning, tool role and tool-result ordering.
- Qwen Cloud documents `--enable-auto-tool-choice --tool-call-parser qwen4` for vLLM and `--tool-call-parser qwen4` for SGLang. TTDD's custom runner does not use either engine; its native parser is the one exercised by the Qwen4 special-token XML tests.
- A new opt-in Qwen Cloud gateway forwards Responses/Anthropic hosted-tool requests, plus Chat code-interpreter/search flags, to Qwen Cloud and passes its SSE/JSON through. It does not run cloud tools on the local cluster; see the [gateway report](2026-12-17-qwen4-cloud-tools-gateway.md).

## Still open for Qwen 4 Flash readiness

- **Exact Qwen 4 tokenizer/encoder path.** TTDD currently uses the `tokenizer-compat` Hugging Face tokenizer and Jinja rendering. The reference `Qwen4Tokenizer` uses tiktoken and segmented `allow_special` encoding, which is required to reproduce exact Qwen 4 token IDs and to guarantee control-token anti-injection in message data. The compat path is the bridge for a model package that ships those files, not a replacement for the reference encoder.
- **Incremental tool-call argument streaming.** Chat, Responses and Anthropic now emit complete function/custom calls at the end of a `<tool_call>` block while generation is still running. The Qwen Cloud API additionally streams function-name and argument fragments; TTDD still holds a call's partial XML until its block closes.
- **Hosted built-in tools and MCP.** Local execution is not implemented. They are available only through the opt-in Qwen Cloud gateway and its API key/model/region configuration; a self-hosted local request that declares one without the gateway fails closed.
- **Runtime limits.** The serving limits remain 262,144 tokens; Qwen 4's 1M context and 256K reasoning budget need a qualified model package, cache budget and deployment configuration before being exposed.
- **Constrained decoding coverage.** The distributed XGrammar token-mask path now covers structured output and forced/allowed tool choice (see [distributed grammar-constrained decoding](2026-12-16-distributed-grammar-constrained-decoding.md)). Custom regex inputs and Lark grammars remain post-generation checks, and XGrammar ignores a few keywords (for example `not`) that TTDD's validator still enforces.

## Verification

The Qwen 4 compatibility tests run through the same `swift test` filters as the API suite. They cover the official Qwen 4 template, `tokenizer-compat` discovery, special-token decoding, special-token tool parsing, Qwen 3.8/4 effort resolution, developer-role normalization, the reasoning alias, and tool-result ordering. The focused suite passed **159 tests** on `node1` in a detached worktree; the deployed `ttdd` process was not restarted or rebuilt.

The probe also loaded the official Qwen4 `tokenizer-compat/` files (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`) with the official `chat_template.jinja`, rendered a prompt containing a tool definition and a `tool` result, and verified that Qwen4's special `<tool_call>`/`</tool_call>` tokens survive decoding. That verification used a temporary external test and the actual tokenizer assets were not added to the repository.
