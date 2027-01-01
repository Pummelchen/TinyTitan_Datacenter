# OpenCode configuration for TTDD

TTDD serves an OpenAI-compatible endpoint that both OpenCode clients use:

- **OpenCode CLI** (`opencode`, `opencode run`, the TUI)
- **OpenCode macOS desktop app**

Both read the **same** global config through the shared background service, so
there is one provider file, not one per client. A desktop-only config does not
exist; `~/.config/opencode/cli.json` is the separate, optional home for
terminal-only preferences (theme, keybinds, input) and is not shipped here.

## Files

| File | Purpose |
|---|---|
| [`opencode.jsonc`](opencode.jsonc) | The `ttdd` provider, the local `qwen3.8-flash-next` model with its sampling defaults and effort variants, the Mistral 5 Nano model entry, and the optional Qwen Cloud `qwen4-35b-a3b` model |
| [`opencode.live.jsonc`](opencode.live.jsonc) | Sanitized TTDD-only copy of the live CLI/app config with one consolidated `ttdd` provider, a loopback endpoint, and a placeholder API key |

`opencode.live.jsonc` contains only the consolidated TTDD provider and placeholder endpoint and API key. Edit those values locally before use. The original live config remains outside git to avoid committing unrelated providers or credentials.

## Install

```sh
mkdir -p ~/.config/opencode
cp configs/opencode/opencode.jsonc ~/.config/opencode/opencode.jsonc
opencode models | grep ttdd        # -> ttdd/qwen3.8-flash-next
opencode models | grep mistral     # -> ttdd/mistral-5-nano
opencode models | grep qwen4       # -> ttdd/qwen4-35b-a3b when Qwen Cloud is enabled
```

- macOS and Linux use `~/.config/opencode/`; if `XDG_CONFIG_HOME` is set, use
  `$XDG_CONFIG_HOME/opencode/`.
- Config reloads without a restart; `opencode service restart` only if the
  service is already running and does not pick the file up. `/reload` forces a
  full reload in the app or TUI.
- If the file already exists, **merge** the `providers.ttdd` block instead of
  replacing it — other providers typically live there too.
- `apiKey` is arbitrary: the server does not authenticate. Never commit real
  provider keys; this file is the only one that belongs in the repository.
- The server binds `127.0.0.1` by default. Remote clients must use an SSH tunnel
  (`ssh -N -L 8080:127.0.0.1:8080 node1`). Exposing it on a LAN interface
  requires an explicit trusted-network opt-in (`TTDD_BIND_HOST=0.0.0.0` and
  `TTDD_ALLOW_INSECURE_NETWORK=1`), because the API has no authentication or TLS.

## Using it

```sh
opencode run -m ttdd/qwen3.8-flash-next "explain this function"
opencode run -m ttdd/qwen3.8-flash-next#off "answer in one sentence"   # no scratchpad
opencode run -m ttdd/qwen3.8-flash-next#low "summarise this log"
opencode run -m ttdd/qwen3.8-flash-next --file photo.jpg "name the subject"
opencode run -m ttdd/mistral-5-nano#low "difference swift vs c++ in detail in 10 chapters"
```

| Variant | Effect |
|---|---|
| `#off` | `enable_thinking: false` — the template prefills a closed scratchpad, the answer starts immediately |
| `#low` / `#medium` / `#xhigh` | `reasoning_effort`; `xhigh` is the default |

Mistral 5 Nano uses only its native `#low`, `#high`, and `#max` ladder; the
tuned standard default remains `#low`. The default body uses Mistral's
reference sampling (`temperature=1.0`, `top_p=1.0`, `top_k=0`, `min_p=0.005`,
penalties off) and `preserve_thinking=true`. `#high` is reserved for adversarial
audits and `#max` is the deepest mode; omitted effort remains `low`, and other
effort spellings are rejected by the URL API (there is no `medium`, `off`, or
`xhigh` mode for V3 Nano). The model always emits reasoning
between `[THINK]` and `[/THINK]`; its runner default of 64 tokens is too short
to reach the final answer, so use a large output budget. The default selector
is `ttdd/mistral-5-nano`, and the `ttdd` provider is consolidated under one
TTDD endpoint. The repository template uses `http://127.0.0.1:8089/v1`; the
live config uses the active Mistral endpoint. Other models may require a
different TTDD endpoint.

## What the server does with these fields

- `max_tokens` is the output cap (`maxTokensField`), not `max_completion_tokens`.
- Reasoning arrives in `reasoning_content` and is rendered by the clients
  separately; `preserve_thinking: true` sends prior turns' reasoning back inside
  `<think>…</think>` (and Mistral `[THINK]…[/THINK]` tokens for Nano history).
- `/v1/models` advertises `capabilities.{vision,video,pdf,reasoning,reasoning_efforts,temperature,streaming}`,
  `architecture.modality`, `input_modalities`, `context_length` and
  `max_model_len`, so discovery does not depend on failing a request.
- The model is served as `qwen3.8-flash-next`; the older
  `qwen3.8-flash-next-hybrid` ID is still accepted by the server, but it is not a
  catalog ID here.

## Optional Qwen Cloud upstream

`qwen4-35b-a3b` is not served by the four-node local model. The server advertises
it only when it is started with a Qwen Cloud key (`TTDD_QWENCLOUD_API_KEY` or
`DASHSCOPE_API_KEY`); requests for that model, and requests for any model that
declare Qwen Cloud hosted tools, are forwarded to Qwen Cloud. The optional
`TTDD_QWENCLOUD_BASE_URL`, `TTDD_QWENCLOUD_ANTHROPIC_BASE_URL` and
`TTDD_QWENCLOUD_MODEL` variables select the region/model. Hosted-tool requests
incur Qwen Cloud search, image, parsing and token charges and send the request
content to Qwen Cloud. The TTDD endpoint has no authentication, so do not expose
it to an untrusted network while a cloud key is configured.

The hosted surfaces are:

- Responses API: `web_search`, `web_extractor`, `code_interpreter`,
  `web_search_image` (`t2i_search` alias), `image_search` (`i2i_search` alias),
  `mcp`, `file_search`, and a `pdf_parsing` compatibility marker (Qwen Cloud
  parses PDF content supplied through `input_file`; the marker is not forwarded
  as a tool).
- Anthropic Messages API: `web_search`/`web_search_20250305`,
  `web_fetch`/`web_fetch_20250910`, and the same `pdf_parsing` marker. If a
  client sends web fetch/extraction without web search, the gateway adds the
  required `web_search_20250305` companion and the Qwen Cloud client-identifier
  text in `system`.
- Chat Completions: `code_interpreter` and `web_search` built-in declarations
  are translated to Qwen Cloud's `enable_code_interpreter` and `enable_search`
  request flags; explicit top-level flags are forwarded unchanged. Other hosted
  tools are rejected with a 400 because Qwen Cloud exposes them only on the
  Responses or Anthropic interfaces.

## Limits worth knowing

- Nano's `limit.context` is **1,048,576** and its standard default reasoning
  variant is `#low` (`#high` and `#max` are opt-in variants). The **32 K** window remains the conservative zero-swap qualification
  baseline at the 3,392 cache budget; larger contexts can page, so keep agent
  sessions compact and qualify longer contexts before relying on them.
- The engine decodes greedily unless temperature > 0; the defaults above sample.
  A seeded request reproduces from a settled state, not across a prompt change.
