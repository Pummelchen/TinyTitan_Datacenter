# Supported AI coder configurations (macOS)

TTDD ships sanitized configuration templates for the supported AI coding
clients on this MacBook. Secrets and live keys stay outside git.

| Coder | Template | Installed config | Notes |
|---|---|---|---|
| **Vibe** (Mistral coder desktop app) | [`vibe/config.toml`](vibe/config.toml), [`vibe/.env.example`](vibe/.env.example) | `~/.vibe/config.toml`, `~/.vibe/.env` (mode 600) | Direct Mistral API models plus `ttdd-nano` on node1 over Tailscale; see [`vibe/README.md`](vibe/README.md) |
| **OpenCode CLI** | [`opencode/opencode.jsonc`](opencode/opencode.jsonc), [`opencode/opencode.live.jsonc`](opencode/opencode.live.jsonc) | `~/.config/opencode/opencode.jsonc` | `ttdd` provider; default `ttdd/mistral-5-nano`; see [`opencode/README.md`](opencode/README.md) |
| **OpenCode macOS GUI app** | Same shared file as OpenCode CLI | `~/.config/opencode/opencode.jsonc` | The desktop app and CLI use the same background service and global config; there is no separate GUI provider file. `~/.config/opencode/cli.json` is optional CLI-only UI preferences. |

## Quick compare

- **Vibe**: native macOS Mistral coder app; configured in
  `~/.vibe/config.toml` with `MISTRAL_API_KEY` (aliased as
  `MISTRAL_DIRECT_API_KEY` for Vibe Desktop's generic Mistral provider) and
  `TTDD_API_KEY=ttdd` (node1 TTDD OpenAI-compatible server at
  `http://100.121.201.101:8089/v1`).
- **OpenCode CLI**: terminal client using `~/.config/opencode/opencode.jsonc`;
  TTDD endpoint at `http://127.0.0.1:8089/v1` by default in the repo template,
  with live/Tailscale endpoints adjusted locally.
- **OpenCode macOS GUI app**: uses the same `~/.config/opencode/opencode.jsonc`
  as the CLI; reload with `opencode reload` or restart the app after edits.

Never commit real API keys or a populated `~/.vibe/.env`; only the templates
and placeholder env file belong in the repository.
