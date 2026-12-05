# OpenCode provider for TinyTitan Datacenter (TTDD)

`opencode.json` adds the 4-node **TinyTitan Datacenter** (`ttdd serve`) cluster to [OpenCode](https://opencode.ai) as the provider `ttdd` (**TinyTitan Datacenter**), with `qwen3.8-flash-next-hybrid` as the default model.

It lives under `plugins/opencode-ttdd/` rather than the repository root so a root `opencode.json` does not override the default model for anyone running OpenCode inside this checkout.

## Usage

Merge the `provider.ttdd` block into `~/.config/opencode/opencode.jsonc` (which both the OpenCode macOS Desktop app and CLI read), and start `ttdd serve` on `node1`–`node4` with `--host 0.0.0.0 --port 8080` on rank 0 (`node1`):

```bash
opencode models ttdd
opencode -m ttdd/qwen3.8-flash-next-hybrid
```

## Wired settings

| Setting | Value | Why |
| --- | --- | --- |
| `name` | `TinyTitan Datacenter` | Display name in OpenCode's provider picker |
| `baseURL` | `http://node1.local:8080/v1` | Rank 0 (`node1`) default `--port 8080` (avoids colliding with local TinyTitan on `127.0.0.1:8080`) |
| Model key | `qwen3.8-flash-next-hybrid` | Exact ID reported by `GET /v1/models` (`OpenAIModelInfo` in `Sources/CLI/OpenAIServer.swift`) |
| `limit.context` | `262144` | Full 256K native context window of Qwen 3.8 Flash Next (`ttdd serve --max-context 262144`, default) |
| `limit.output` | `262144` | No artificial output cap — bounded only by the model's 256K architecture window (`262144 - prompt_tokens`) |
| `timeout` | `false` | Allows long cold prefills without client-side timeout |

## Thinking modes

Qwen 3.8 Flash Next supports four reasoning effort variants matching its chat template:

| Variant | `reasoningEffort` | Notes |
| --- | --- | --- |
| `off` | `off` | Thinking disabled |
| `low` | `low` | Low reasoning budget |
| `medium` | `medium` | Medium reasoning budget |
| `xhigh` | `xhigh` | Maximum reasoning budget (`high` is disabled in the template) |
