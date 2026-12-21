# Claude for Mac -> TTDD gateway on the MacBook

Status as of 2026-12-17 18:19: **removed locally** at the user's request;
Claude Desktop was returned to its standard `Claude` profile. The integration
is inactive. The 3P profile, LaunchAgents, and stable bridge copy were moved to
`~/Library/Application Support/Claude-3p.ttdd-backup-20261217/`; the repo
artifacts remain for reference. This document records the prior setup and its
testing, not a live configuration.

Original status: configured on the MacBook against Claude Desktop 19.28495.1. The live
TTDD ranks were **not** restarted or redeployed for this work; they remain on the
`006718e8` build. The Claude app and the two MacBook launch agents are running.

## Result

Claude Desktop is in third-party inference mode (the separate `Claude-3p`
profile) with one model entry:

- Model route sent to the gateway: `claude-sonnet-4-6`
- Display label: `Qwen3.8 Flash Next (TTDD)`
- TTDD model actually invoked: `qwen3.8-flash-next`
- App effort: low / medium / high / max (Max is passed to TTDD as `xhigh`)
- Health state: `provider_answered_a_test`
- Model discovery: off; picker is built from `inferenceModels` (`picker = 1`)
- Auto mode: deliberately off (`autoModeEnabled: false`); TTDD does not implement
  the gateway's provider-side Auto-mode safety review (`safeguards`)

The Claude-facing name must look like an Anthropic model. Claude Desktop
rejected `qwen3.8-flash-next` with:

```text
inferenceModels: "qwen3.8-flash-next" is not an Anthropic model and was removed
from the list — expected a gateway model route referencing an Anthropic model
(e.g. claude-sonnet-5, anthropic/claude-*). Name routes to match the underlying
model.
```

Therefore a loopback bridge translates the model route while TTDD itself
continues to serve its configured model ID. No TTDD code change is required.

## Topology

```text
Claude Desktop (Claude-3p profile)
  -> http://127.0.0.1:18081   node bridge (Claude model route -> qwen3.8-flash-next)
  -> http://127.0.0.1:18080   SSH local-forward LaunchAgent
  -> node1:8080               live ttdd
```

Both local listeners bind loopback only. The bridge is:

- Source: [tools/claude_desktop_gateway_proxy.js](../../tools/claude_desktop_gateway_proxy.js)
- Installed copy: `~/Library/Application Support/TTDD/claude-desktop-gateway-proxy.js`
- Run by `~/Library/LaunchAgents/com.pummelchen.ttdd-claude-proxy.plist`
- Tunnel run by `~/Library/LaunchAgents/com.pummelchen.ttdd-claude-gateway.plist`

The tunnel command is:

```sh
ssh -N -T \
  -o BatchMode=yes -o ExitOnForwardFailure=yes \
  -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18080:127.0.0.1:8080 node1
```

Both LaunchAgents use `RunAtLoad` and `KeepAlive`. The bridge rebinds to
loopback after a restart.

## Claude Desktop local configuration

The configuration is read from the macOS local third-party profile; Developer
Mode was not needed to make the app consume it:

- `~/Library/Application Support/Claude-3p/configLibrary/_meta.json`
  - `{"appliedId":"00000000-0000-4000-8000-000000000114"}`
- `~/Library/Application Support/Claude-3p/configLibrary/00000000-0000-4000-8000-000000000114.json`
  - the active 3P configuration
- `~/Library/Application Support/Claude-3p/claude_desktop_config.json`
  - `deploymentMode: "3p"`

The relevant configuration shape is:

```json
{
  "inferenceProvider": "gateway",
  "inferenceCredentialKind": "static",
  "inferenceGatewayBaseUrl": "http://127.0.0.1:18081",
  "inferenceGatewayApiKey": "ttdd-local",
  "inferenceGatewayAuthScheme": "bearer",
  "autoModeEnabled": false,
  "deploymentMode": "3p",
  "inferenceStreamIdleTimeoutSec": 900,
  "modelDiscoveryEnabled": false,
  "inferenceModels": [
    {
      "name": "claude-sonnet-4-6",
      "labelOverride": "Qwen3.8 Flash Next (TTDD)",
      "behavesAs": "claude-sonnet-4-6",
      "maxEffort": "max"
    }
  ],
  "defaultModelEffort": "high"
}
```

The app replaces the API key value with its own macOS-keychain-sealed value
(`__sealed__:v1:...`). The local key is only a non-secret placeholder because
TTDD does not authenticate this loopback endpoint.

### Configuration warning fix (2026-12-17)

Claude Desktop 19.28495.1 showed **Configuration may need attention** on the
3P profile with the initial hand-written config. Two legacy keys were present:

- `inferenceGatewayAutoModeServerChecks` is deprecated in favor of
  `autoModeEnabled` on this app version.
- `disableDeploymentModeChooser` is superseded by `deploymentMode`.

Both keys, plus the now-unneeded Auto-mode tier tags, were removed. The config
now sets `autoModeEnabled: false` and `deploymentMode: "3p"` in the local
managed config. The old managed configuration used for the warning was saved
at `/tmp/claude-3p-config.before-warning-fix.json` during the fix; do not treat
that temporary file as authoritative.

Auto mode is disabled because TTDD does not implement the gateway's
provider-side Auto-mode safety review. Leaving it on would eventually make
Auto-mode turns fail or ask for approval instead of sending the expected review
shape. Use Manual/Plan modes with this bridge.

## Bridge behavior

- Rewrites the top-level JSON `model` field on POST requests to
  `qwen3.8-flash-next`. The Claude app therefore keeps its recognised model
  route while the backend sees its own model ID.
- Relays every other method/path and preserves streaming SSE chunks without
  buffering.
- Handles `HEAD /` locally with 200 for the app's host probe.
- For streaming `POST /v1/messages` requests, starts a synthetic SSE response
  after 2 seconds if TTDD has not sent headers, then emits a `:` ping every 10
  seconds until TTDD starts responding. This keeps the client's stream-idle
  timer alive through a slow prefill. The timing is configurable with
  `TTDD_BRIDGE_EARLY_SSE_MS` (default 2000) and `TTDD_BRIDGE_PING_MS` (default
  10000). If TTDD later returns a non-2xx status, the bridge converts the body
  into an Anthropic SSE `error` event.
- The app probes a gateway with a one-message, `max_tokens: 1` request. The
  bridge detects only that shape and returns a minimal valid Messages response
  after checking TTDD `/ready`; it does not invoke a model for the probe. This
  prevents a false "unreachable" while TTDD is doing a long prefill. Set
  `TTDD_BRIDGE_STUB_HEALTH=0` in the LaunchAgent to forward the probe to the
  model instead.
- Logs only method, path, model rewrite, and status metadata (no prompts or
  response bodies) to `~/Library/Logs/ttdd-claude-gateway-proxy.log`.

## Verification performed

1. Tunnel and bridge: `/ready` through `http://127.0.0.1:18081` returned 200.
2. TTDD `/v1/models` through the tunnel returned the `qwen3.8-flash-next` model
   with 262,144-token context and effort support including `xhigh`.
3. `POST /v1/messages/count_tokens` through the bridge with
   `"model":"claude-sonnet-4-6"` returned `{"input_tokens":53}`, and the bridge
   log showed the rewrite to `qwen3.8-flash-next`.
4. A local fake upstream test confirmed SSE pass-through and model rewrite
   (`stream=true`, `max_tokens=32`, model changed at the upstream).
5. Claude Desktop logs show:
   - `[custom-3p] 3P mode active { provider: 'gateway' }`
   - `Model discovery: off ...; picker = 1 (inferenceModels)`
   - `ConfigHealth recomputed { state: 'provider_answered_a_test', provider: 'gateway' }`
   - no `inferenceModels ... not an Anthropic model` warning on the final launch.

Not exercised in this pass: an actual Claude Desktop chat turn against TTDD.
The MacBook was configured while TTDD was busy with a 70,335-token prefill, so
the real generation call was not forced. The bridge's token-count and streaming
paths were verified independently.

## Known limits

- The app recognizes `claude-sonnet-4-6`, whose shipped runtime descriptor is a
  1,000,000-token input context. TTDD advertises and supports 262,144 tokens.
  Normal sessions below 262k work; a conversation that the app allows to grow
  beyond that will be rejected by TTDD rather than auto-compacted by the app.
- This is the separate `Claude-3p` profile. The standard Claude.ai account
  profile, its chats, and its `mcpServers` configuration (including the local
  Gitea MCP server) are not copied into `Claude-3p`. The standard profile was
  left untouched.
- `disableDeploymentModeChooser` removes the Claude.ai account choice from the
  3P profile. To revert to the standard app, quit Claude and remove or rename
  the `Claude-3p/configLibrary/_meta.json` and active profile file; the normal
  `Claude` profile remains available. The two LaunchAgents can then be removed.

## Background sessions, forks, and concurrency (2026-12-17 review)

Verdict: the live TTDD server can accept a second Claude session or fork, but it
is **not ready for parallel background coding**. It has one model generation
slot and serializes every generation endpoint.

- The deployed process is `ttdd serve`, not the concurrent `serve-pipeline`.
- `OpenAIClusterRouter.sessionLock` wraps local generation in both
  `Sources/CLI/OpenAIServer.swift:1613` and
  `Sources/CLI/ProtocolAdapters.swift:1341`. That covers Chat Completions,
  Responses, Anthropic Messages, compaction, and the background Responses
  worker.
- `OpenAIHTTPServer.acceptConnections()` accepts additional clients on their own
  threads while one generation runs (`Sources/CLI/OpenAIServer.swift:2635`), so
  `/health`, `/ready`, discovery, and status polling stay responsive. The
  queued client's model call blocks on `sessionLock` until the active request
  finishes.
- The lock is not a fair, prioritized, or depth-limited queue. A long
  background generation can block a foreground request, and many forked
  sessions can accumulate waiting threads with their request bodies retained.
- OpenAI `background: true` Responses do run on a background DispatchQueue and
  can be cancelled, but the worker still waits on the same `sessionLock`
  (`Sources/CLI/ProtocolAdapters.swift:3158`). Claude Desktop uses Anthropic
  Messages, so that endpoint is not a parallel path for the app anyway.
- `serve-pipeline` supports up to `--streams` (default 32) concurrent requests,
  but currently implements only `GET /v1/models` and
  `POST /v1/chat/completions`, using separate pipeline stage artifacts. It has
  no Anthropic Messages or Responses surface, so Claude Desktop cannot be
  pointed at it through the current bridge.

Claude Code's background-session and fork features (`/fork`, `claude --bg`,
`--fork-session`) are separate Claude Code client sessions. TTDD is stateless
between Messages calls and has no session/fork object; each client session
simply becomes another `/v1/messages` request. A fork that shares history with
its parent can benefit from TTDD's prefix cache only after the first request has
written that prefix; it still cannot generate concurrently.

At review time TTDD was occupied by a 70,335-token prefill that had been running
for several minutes, illustrating the queueing problem. The Claude app's health
state is not a capacity signal because the bridge answers its health probe
locally after checking `/ready`.

Practical guidance:

- One background session at a time with no competing foreground generation:
  acceptable on latency, subject to the 262k context limit.
- Fork plus original, multiple background sessions, or a swarm of subagents:
  not ready; model turns are strictly serial and can starve each other.
- True parallel readiness would require a concurrent live server with
  Anthropic Messages/Responses support, plus explicit queue/priority limits; or
  a second independent four-node TTDD replica. The current pipeline prototype
  is not a drop-in replacement.

## Cross-session prompt-cache reuse

Prompt caching is **global to the running TTDD service**, not scoped to a
Claude session, model route, or API key. A second or third Claude session can
therefore read a cached prefix when its rendered prompt starts with exactly the
same tokens. This is implemented by the process-wide `cachedPrefixes` store in
`Sources/Runtime/DistributedBackend.swift` and used by `ServeCommand` before
prefill.

What a fork or sibling session can reuse:

- A forked Claude Code session that keeps the parent conversation prefix and
  appends a new turn can restore the parent snapshot. The restore requires the
  cached tokens to be a strict prefix of the new prompt; TTDD stores the prompt
  with its final token excluded, so appending the child turn is the intended
  case.
- Independent sessions can share only the prefix that is actually identical
  before the conversation diverges, usually the system prompt and tool schema.
  They cannot reuse each other's unique conversation context. That common
  prefix is cached only at a cache-control breakpoint (or as part of a full
  prompt that another request happens to extend), so the Claude app needs to
  mark it with `cache_control`. The Anthropic path is cache-enabled by default
  including the implicit full prefix, with a 300-second TTL
  (`Sources/CLI/ProtocolAdapters.swift:4333`); OpenAI defaults to 30 minutes.

Limits that matter with two or three sessions:

- The prompt cache holds at most **eight** exact token-prefix snapshots
  (`Sources/Runtime/DistributedBackend.swift:8045`), not one per session. Each
  request can write several snapshots, one per cache breakpoint plus the full
  prefix. Three sessions with several breakpoints can evict each other's useful
  prefixes. This is unrelated to the `--cache-capacity 3392` expert-cache budget.
- A snapshot's TTL starts when it is captured during prefill and is refreshed
  on a hit. It is not extended by completing the parent generation. A fork that
  waits behind a long prefill or a long decode can miss the 300-second window.
- Cache entries live in process memory. A TTDD restart clears them, and image /
  PDF / video prompts bypass the prefix cache
  (`ServeCommand.swift:831`).
- Cache hits improve prefill/TTFT only. They do not relax the single
  `sessionLock` generation slot: a second or third session still queues behind
  the active generation. A cache hit is reported through
  `cache_read_input_tokens` and the `/v1/usage` ledger.

Practical pattern: fork while the parent's last request is still warm, keep the
system prompt and tool definitions identical, avoid many simultaneous forks
with distinct breakpoints, and do not count on a cache hit after a long queue or
a restart.

### Observed Claude Code timeout with a large initial prompt (2026-12-17)

A Claude Code background session started from the Claude app failed and showed
`Request failed. Retrying now...`. The app and bridge were healthy; this was a
prefill-time timeout.

- `~/Library/Logs/Claude-3p/cli-diagnostics.jsonl` shows
  `cli_api_retry` with `error_kind: "api_timeout"`,
  `cause_name: "ConnectionIdleError"`, and `attempt_duration_ms` of about
  304,000 ms (5 minutes) for attempts 1 and 2. There was no API response.
- The bridge log shows `POST /v1/messages?beta=true ... upstream-error=socket
  hang up` at the same times. That is the client aborting and the bridge
  closing the upstream request; TTDD did not return an HTTP error.
- The background Code request had `stream=true`, `max_tokens=32000`,
  `messages=1`, and 17 tools. TTDD's rank-0 metrics for the active 28,693-token
  prompt read `prefill_tokens: 3584` at `prefill_elapsed_ms: 285760`, about
  12.5 tokens/s, after roughly five minutes of prefill. At that rate the full
  prefill alone would take about 38 minutes; earlier samples were around
  16-17 tokens/s, still well over the timeout.
- Claude Code's default gateway stream idle timeout is 300 seconds. Client
  retries arrive while TTDD is still prefilling, and each retry starts again.
  The title-generation request for the same huge pasted prompt also timed out,
  at 15-30 seconds.

This is the single-slot/large-prefill constraint, not a credential or
configuration failure. Options:

1. Stop the retrying background session. Continuing it just refills the single
   TTDD slot and prevents other requests from running.
2. Reduce the initial message and tool schema size. A prompt in the low
   thousands of tokens should complete prefill in seconds; a ~29k prompt does
   not fit the Code tab's timeout. Avoid pasting huge instruction files and
   unused credentials into the opening message; reference files instead.
3. `inferenceStreamIdleTimeoutSec` can be raised from the 300-second default
   (the app accepts up to 1800 seconds, and the Code tab's effective limit is
   about 900 seconds). This is useful for moderate prompts, but it does not fix
   a 28k prompt at the observed throughput.
4. The bridge now implements the early SSE heartbeat (`TTDD_BRIDGE_EARLY_SSE_MS`,
   default 2 seconds; `TTDD_BRIDGE_PING_MS`, default 10 seconds) and the Claude
   profile sets `inferenceStreamIdleTimeoutSec: 900`. This removes the
   connection-idle timeout for slow prefills, but the Code tab still has its
   own no-output ceiling. TTDD prefill throughput or a much smaller prompt is
   required for the 28k-prompt case.

The session's initial prompt is also large enough to include the pasted setup
text and multiple live credentials. Those values should be rotated and moved
out of prompts and session logs; I do not reproduce them here.

### Claude timeout versus OpenCode (configuration difference)

OpenCode's TTDD-compatible provider in `~/.config/opencode/opencode.jsonc` is
configured with `timeout: false`, `headerTimeout: false`, and
`chunkTimeout: false`, so it waits indefinitely for the first response. Claude
Desktop exposes `inferenceStreamIdleTimeoutSec` (default 300 seconds, maximum
1800), but the Code tab has an additional no-output limit, so it cannot be set
to wait forever. That is the practical incompatibility—not the Anthropic
Messages protocol and not TTDD authentication.

There is No way to configure Claude Desktop to wait indefinitely like OpenCode's
provider settings. For background Claude Code sessions on this cluster, the
initial context/tool payload must stay small enough to finish prefill inside
Claude's limits. The bridge now emits SSE keep-alive pings and Claude is set to
`inferenceStreamIdleTimeoutSec: 900`; this removes the connection-idle failure
for slow prefills, but the Claude Code tab's own no-output ceiling remains. The
alternative is to use OpenCode for long-prefill work.

### Implementation verification (2026-12-17)

- The bridge's early-SSE path was live-tested against TTDD with a 484-token
  streaming prompt: three `: ttdd-prefill-ping` comments arrived before
  `message_start`, and the TTDD response then streamed normally.
- The Claude profile has `inferenceStreamIdleTimeoutSec: 900`; the effective
  app configuration includes 900 and no configuration-deprecation warnings.
- The failing background Code session was stopped to reload the app. After
  that stop, TTDD held an orphaned 28,693-token prefill (rank 0 reported
  `prefill_tokens: 0` for over six minutes with no client connection). A
  coordinated kill/restart of all four ranks via their supervisors cleared it;
  the cluster returned `/ready` 200 and `state: idle`. This remains a
  cancellation/cleanup risk: if a client dies while TTDD is prefilling, the
  slot may need an all-rank restart. Do not use a single-rank restart (see the
  autostart report).

## Re-check recipe

```sh
launchctl print gui/$(id -u)/com.pummelchen.ttdd-claude-gateway | grep -E 'state =|pid ='
launchctl print gui/$(id -u)/com.pummelchen.ttdd-claude-proxy | grep -E 'state =|pid ='
curl -sS http://127.0.0.1:18081/ready
curl -sS -H 'anthropic-version: 2023-06-01' \
  -H 'content-type: application/json' \
  --data-binary '{"model":"claude-sonnet-4-6","messages":[{"role":"user","content":"hello"}]}' \
  http://127.0.0.1:18081/v1/messages/count_tokens
tail -20 "$HOME/Library/Logs/ttdd-claude-gateway-proxy.log"
```

TTDD's own Anthropic endpoint remains the direct target for non-Claude Desktop
clients; OpenCode continues to use the local OpenAI-compatible provider.
