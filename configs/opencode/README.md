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
| [`opencode.jsonc`](opencode.jsonc) | The `ttdd` provider, the `qwen3.8-flash-next` model, its nine sampling defaults and the four effort variants |

## Install

```sh
mkdir -p ~/.config/opencode
cp configs/opencode/opencode.jsonc ~/.config/opencode/opencode.jsonc
opencode models | grep ttdd        # -> ttdd/qwen3.8-flash-next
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
```

| Variant | Effect |
|---|---|
| `#off` | `enable_thinking: false` — the template prefills a closed scratchpad, the answer starts immediately |
| `#low` / `#medium` / `#xhigh` | `reasoning_effort`; `xhigh` is the default |

## What the server does with these fields

- `max_tokens` is the output cap (`maxTokensField`), not `max_completion_tokens`.
- Reasoning arrives in `reasoning_content` and is rendered by the clients
  separately; `preserve_thinking: true` sends prior turns' reasoning back inside
  `<think>…</think>`.
- `/v1/models` advertises `capabilities.{vision,video,pdf,reasoning,temperature,streaming}`,
  `architecture.modality`, `input_modalities`, `context_length` and
  `max_model_len`, so discovery does not depend on failing a request.
- The model is served as `qwen3.8-flash-next`; the older
  `qwen3.8-flash-next-hybrid` ID is still accepted by the server, but it is not a
  catalog ID here.

## Limits worth knowing

- Only the **32 K** context window has a zero-swap qualification at the 3,392
  cache budget. `limit.context` is set to the server's 262,144 ceiling, so a
  prompt near it will page; keep agent sessions compact.
- The engine decodes greedily unless temperature > 0; the defaults above sample.
  A seeded request reproduces from a settled state, not across a prompt change.
