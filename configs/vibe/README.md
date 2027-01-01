# Vibe configuration for TTDD

Vibe is the Mistral coder desktop app for macOS. This directory contains the
supported Vibe configuration for the TTDD MacBook:

| File | Purpose |
|---|---|
| [`config.toml`](config.toml) | Vibe providers and models: direct Mistral API (`vibe-mistral`, `vibe-flash`, `vibe-nano`) and the TTDD node1 server (`ttdd-nano`) |
| [`.env.example`](.env.example) | Template for `~/.vibe/.env`; the real `.env` contains secrets and is gitignored |

## Install

```sh
mkdir -p ~/.vibe
cp configs/vibe/config.toml ~/.vibe/config.toml
cp configs/vibe/.env.example ~/.vibe/.env
chmod 600 ~/.vibe/.env
# edit ~/.vibe/.env: set MISTRAL_API_KEY; keep
# MISTRAL_DIRECT_API_KEY=${MISTRAL_API_KEY} and TTDD_API_KEY=ttdd
```

Restart Vibe after changing `~/.vibe/config.toml` or `~/.vibe/.env`.

## Models

| Picker alias | API model ID | Provider | Endpoint | Context | Thinking levels |
|---|---|---|---|---|---|
| `ttdd-nano` | `mistral-5-nano` | `ttdd` | `http://100.121.201.101:8089/v1` (node1 over Tailscale) | 1,048,576 | `low`, `high`, `max` |
| `vibe-mistral` | `mistral-large-4-0` | `mistral` | `https://api.mistral.ai/v1` | 1,048,576 | `low`, `medium`, `high` |
| `vibe-flash` | `mistral-5-0-flash` | `mistral` | `https://api.mistral.ai/v1` | 1,048,576 | `low`, `high`, `max` |
| `vibe-nano` | `mistral-5-0-nano` | `mistral` | `https://api.mistral.ai/v1` | 1,048,576 | `low`, `high`, `max` |

`active_model` in `config.toml` defaults to `ttdd-nano`. Change it to
`vibe-mistral`, `vibe-flash`, or `vibe-nano` to make a different entry the
default. The template also sets `auto_compact_threshold = 128_000` and
`enable_telemetry = false` above the first TOML table.

The `ttdd-nano` entry follows the TTDD defaults: model id `mistral-5-nano`,
1,048,576-token context, `low` default thinking in the native `low`/`high`/`max`
ladder, temperature `1.0`, and zero prices. It uses the `ttdd` generic
OpenAI-compatible provider (`api_style = "openai"`) with `TTDD_API_KEY`.

## Requirements

- **TTDD provider (`ttdd-nano`)**: node1 must be reachable at
  `100.121.201.101:8089` over Tailscale, with the TTDD server running. The
  server requires `Authorization: Bearer ttdd`, corresponding to
  `TTDD_API_KEY=ttdd` in Vibe's `~/.vibe/.env`. Node1 must have the TTDD
  `mistral-5-nano` model loaded; check with
  `curl -H "Authorization: Bearer ttdd" http://100.121.201.101:8089/v1/models`.
- **Direct Mistral provider (`vibe-*`)**: requires a valid `MISTRAL_API_KEY`
  from https://console.mistral.ai/api-keys. The API key belongs only in
  `~/.vibe/.env` and must never be committed.

### Vibe Desktop-specific settings

Keep these settings when copying the template; they work around Vibe Desktop
behavior with generic OpenAI-compatible providers:

- `MISTRAL_DIRECT_API_KEY=${MISTRAL_API_KEY}` in `~/.vibe/.env`, with the
  provider using `api_key_env_var = "MISTRAL_DIRECT_API_KEY"`. Vibe Desktop
  blocks the ambient `MISTRAL_API_KEY` name for generic providers, so the
  provider reads the same key through the alias.
- `api_style = "reasoning"` on the `mistral` provider. Mistral's
  OpenAI-compatible API streams thinking as content blocks and rejects
  `reasoning_content` in assistant history with HTTP 422; the `reasoning`
  adapter uses Mistral's content-block format.

Vibe reads `~/.vibe/config.toml` and `~/.vibe/.env` on startup, so restart
the app after editing either file. If Vibe reports that it cannot find the API
key for `mistral`, verify the `MISTRAL_DIRECT_API_KEY` alias line and restart.
If chat works once and a follow-up returns HTTP 422, verify the provider still
has `api_style = "reasoning"`.

## Related AI coder configs

OpenCode CLI and the OpenCode macOS desktop app share one config at
`~/.config/opencode/opencode.jsonc`; see [`../opencode/README.md`](../opencode/README.md).
See [`../README.md`](../README.md) for the index of supported AI coder configs.
