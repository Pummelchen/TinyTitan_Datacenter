# Node1 LLM tooling prerequisites (2026-12-17)

Status: read-only audit of `node1`, followed on 2026-12-17 by installation of
the requested optional local toolchain via Homebrew. No TTDD deployment was
restarted or changed. Source HEAD for the audit was `35786b01`; the deployed
binary remains `81cb7dd0`.

## Bottom line

Three different things are often called "tool calling":

1. **Standard function/custom tool calls.** TTDD generates the Qwen XML/JSON
   tool call and returns it in the OpenAI/Anthropic response. The application
   executes the function and sends the result back. The TTDD server needs no
   Python, Node, browser, Jupyter, search, PDF or image package for this.
2. **Qwen Cloud built-in tools.** `web_search`, `web_extractor`,
   `code_interpreter`, the image-search tools, PDF parsing and MCP are
   provider-managed Qwen Cloud services. They run on Qwen Cloud, not on node1.
   See [Qwen4 cloud tools and the opt-in Qwen Cloud gateway](2026-12-17-qwen4-cloud-tools-gateway.md).
3. **Agent/client tools on node1.** If an agent such as OpenCode, Claude Code,
   Codex or Qwen Code runs on node1 and executes shell/file tools there, that
   agent needs its CLI plus the usual shell utilities. Those are client
   dependencies, not TTDD server dependencies. Prefer running agents on the
   MacBook; node1 has 8 GiB and is the serving node.

The current node1 already has the required TTDD build/runtime baseline and the
recommended operational utilities. The important gaps are not missing libraries:
`opencode` is not installed, no Qwen Cloud key is configured, and the running
`ttdd` binary predates the cloud gateway. The optional local media/document,
native-build and developer tools listed below were installed after the audit.

## Required

### TTDD build/runtime (all present)

| Item | Current node1 state | Why |
| --- | --- | --- |
| macOS | 27.2.1 | Production platform |
| Xcode | 27.2 | SDK, clang and Swift toolchain |
| Swift | 6.4.2 (Apple Swift 6.4.2) | Builds TTDD and the pinned XGrammar dependency |
| `ttdd` release/build tooling | present at `~/Downloads/TTDD` | Build and serving |
| Model package | `models/qwen38-flash-next-hybrid` present | Local model |
| Thunderbolt ring and `en1` route | configured; default route on `en1` | Model traffic stays on the ring; cloud/SSH traffic stays on management/internet |
| `ttdd` binary built from the cloud-gateway source | **not deployed**: running binary is `81cb7dd0` | The gateway shipped in `35786b01`; rebuild/redeploy is required before cloud tools can work |

XGrammar, SwiftPM dependencies and the C++ XGrammar core are fetched/built by
`swift build`; no system Python, Node or CMake package is required for the TTDD
build. Do not install a second toolchain.

### Qwen Cloud hosted tools (only when enabled)

| Requirement | Current node1 state | Check |
| --- | --- | --- |
| Outbound HTTPS to the chosen Qwen Cloud region | working: `curl` to the Singapore `/compatible-mode/v1/models` returned HTTP **401** with TLS verification **0** | `curl -sS -o /dev/null -w '%{http_code} tls=%{ssl_verify_result}\n' --max-time 15 https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1/models` |
| DNS resolution | present (`dig`/`host` installed) | `dig +short ap-southeast-1.maas.qwencloudapi.com` |
| Trusted system TLS certificates | system trust works; Homebrew `ca-certificates` present | the TLS check above must return `tls=0` |
| Region-specific Qwen Cloud API key | **not configured** on node1 | `test -n "${TTDD_QWENCLOUD_API_KEY:-${DASHSCOPE_API_KEY:-}}"` |
| Gateway environment | set `TTDD_QWENCLOUD_API_KEY` (or `DASHSCOPE_API_KEY`) and optionally `TTDD_QWENCLOUD_MODEL`/`_BASE_URL`/`_ANTHROPIC_BASE_URL`/`_TIMEOUT_SECONDS` | see the gateway report |
| New `ttdd` binary with the gateway | missing from the running `81cb7dd0` build | rebuild before use |

An HTTP 401 with `tls=0` is the expected unauthenticated probe: it proves DNS,
TCP 443 and certificate validation work. It does not prove the key is valid or
that the account/region has billing enabled; make one real cloud call after a
key is set when that is appropriate. The `curl` request does not need a local
web-search/browser/code-execution package because Qwen Cloud executes those
tools.

### Client-side function tools

There is no TTDD package requirement. If a function tool calls a local command,
database, file system, HTTP API or application, the **client** running that
function must provide its dependencies. TTDD returns the tool name and typed
arguments; it does not execute them.

## Recommended on node1 (already present unless noted)

These are the operational/diagnostic baseline for building, inspecting logs,
calling the HTTP APIs and running an agent on node1 when needed. Versions are
the ones observed on 2026-12-17.

| Package/tool | Observed | Use |
| --- | --- | --- |
| Homebrew | present, prefix `/opt/homebrew` | Package management |
| `git` | 2.54.0 | Source/worktree operations |
| `curl` | 8.7.1 | HTTP/TLS diagnostics; TTDD itself uses Swift URLSession |
| `wget` | present | HTTP downloads |
| `jq` | 1.8.2 | JSON/SSE inspection and shell tool scripts |
| `yq` | 4.54.3 | YAML/config inspection |
| `ripgrep` (`rg`) | 16.0.0 | Fast code/file search for agent tools |
| `fd` | 10.5.2 | Fast file discovery |
| `python3` / `pip3` | 3.15.3 / present | Local scripts and test helpers; not needed by the server or cloud code interpreter |
| `uv` | present | Fast Python environment/tool management |
| `node` / `npm` / `npx` | 26.15.0 / 11.21.3 | OpenCode and other JS agent tools; not needed by TTDD |
| `tmux` / `screen` | 3.8a / present | Long-running sessions and logs |
| `openssl` | 4.1.1 | TLS/certificate diagnostics |
| `dig`, `host`, `nc` | present | DNS/port diagnostics |
| `ssh`, `rsync`, `scp`, `unzip`, `tar`, `xz`, `zstd` | present | Deployment, transfer and archives |
| `sqlite3` | present | State/journal inspection |
| `swiftlint` | 0.65.1 | Repository Swift lint |
| `shellcheck`, `shfmt` | present | Shell script hygiene |
| `ruff`, `pytest`, `pydantic`, `cryptography` | present | Python tooling and local probes |
| `gh` | 2.107.0 | GitHub operations |
| `btop`, `htop`, `tree`, `bat` | present | Inspection |
| `tailscale`, `iperf3` | present | Management access and network checks |
| Homebrew `ca-certificates` | present | Certificate management; system/TLS trust still governs curl/URLSession |

No required package is missing from this baseline. `curl` is recommended for
diagnostics but is **not** a runtime dependency of the Swift gateway.

## Recommended only for a specific role

| Role | Add/install | Notes |
| --- | --- | --- |
| Running an agent on node1 | Official system-installed `opencode` (Homebrew formula is 2.5.1) | **Currently missing** on node1. Install only if node1 is an agent host; use the system CLI, not a repo-local copy. OpenCode uses `ripgrep`. |
| Other agent CLIs on node1 | `claude`, `codex`, `qwen` | Currently missing; optional client choice, not a server dependency. |
| Local media tool tasks | `ffmpeg`, ImageMagick (`magick`), `tesseract` | **Installed** 2026-12-17; needed only if an agent executes local audio/video/image conversion rather than using Qwen Cloud multimodal tools. Tesseract has `eng`/`osd` data only. |
| Local document tool tasks | `pandoc`, Poppler (`pdftotext`, `pdfinfo`), `qpdf` | **Installed** 2026-12-17; TTDD's PDF/media input and Qwen Cloud PDF parsing do not require them. |
| Building native dependencies outside SwiftPM | `cmake`, `ninja`, `pkg-config` | **Installed** 2026-12-17. TTDD's SwiftPM/XGrammar build does not need them. |
| Swift formatting outside lint | `swift-format` and `swiftformat` | **Installed** 2026-12-17; the repository gate still uses SwiftLint. |
| Local sandboxed execution | Docker | Installed, but not required for Qwen Cloud code interpreter and consumes memory on an 8 GiB serving node. |
| Editor/watch tooling | `watchman` | **Installed** 2026-12-17; not needed for TTDD, only for JS projects that request it. |

### Installed optional local toolchain (2026-12-17)

These are for local agent/client tasks; they are not TTDD server dependencies
and are not required by the Qwen Cloud hosted tools. They were installed from
Homebrew bottles at the user's request:

| Group | Tools and observed versions |
| --- | --- |
| Local media | `ffmpeg` 9.1 (`ffprobe` included), ImageMagick 7.1.2-37 (`magick`), Tesseract 5.5.5 (`eng` and `osd` language data) |
| Local documents | `pandoc` 3.14, Poppler 26.12.0 (`pdftotext`, `pdfinfo`), `qpdf` 12.4.3 |
| Native builds | `cmake` 4.5.1, `ninja` 1.13.2, `pkg-config` 3.0.11 (Homebrew `pkgconf`) |
| Other developer tools | `swift-format` 604.0.0, `swiftformat` 0.64.8, `watchman` 2026.12.07.00, `socat` 1.8.1.3 |

Install command used:

```sh
HOMEBREW_NO_AUTO_UPDATE=1 brew install \
  ffmpeg imagemagick tesseract pandoc poppler qpdf \
  cmake ninja pkg-config swift-format swiftformat watchman socat
```

The default `ffmpeg`/`imagemagick` formulae were installed (not the `-full`
variants), Tesseract has only English/OSD data, and `pandoc` has no LaTeX/PDF
engine installed. Those are adequate for conversion, OCR and local media work,
but do not add codecs/languages or PDF export without the corresponding
packages.

## Do not install for the Qwen Cloud tools

The following would duplicate provider-managed capabilities and add
memory/disk/security surface for no server-side benefit:

- local Python code-interpreter/Jupyter services;
- local browser automation, Playwright, Selenium, SearXNG or a scraper stack for
  `web_search`/`web_extractor`;
- local image-search or image-similarity stacks for `t2i_search`/`i2i_search`;
- local PDF/OCR services intended to replace Qwen Cloud `pdf_parsing` (Qwen
  Cloud parses the submitted file; the installed `pdftotext`/Tesseract tools are
  for explicit local client work only);
- local Node/Python MCP hosts for Qwen Cloud-hosted MCP;
- local LLM runtimes such as Ollama, MLX, llama.cpp or vLLM. TTDD uses its own
  four-node runner and the opt-in Qwen Cloud route.

The optional local media/document tools installed on node1 are for explicit
client-side work (for example, an agent converting or inspecting local files).
They do **not** replace or power Qwen Cloud built-ins; TTDD does not implement a
local execution mode for those provider tools. The `code_interpreter` and other
provider tools run on Qwen Cloud and are billed by Qwen Cloud.

## Preflight (copy/paste on node1)

```sh
set +e
for c in swift xcodebuild brew git curl jq yq rg fd python3 uv node npm \
         tmux openssl dig host nc ssh rsync sqlite3 swiftlint gh; do
  command -v "$c" >/dev/null 2>&1 || echo "MISSING: $c"
done
for c in ffmpeg magick tesseract pandoc pdftotext pdfinfo qpdf \
         cmake ninja pkg-config swift-format swiftformat watchman socat; do
  command -v "$c" >/dev/null 2>&1 || echo "MISSING optional: $c"
done
if [ -n "${TTDD_QWENCLOUD_API_KEY:-${DASHSCOPE_API_KEY:-}}" ]; then
  echo "Qwen Cloud key: present (value not shown)"
else
  echo "Qwen Cloud key: MISSING"
fi
curl -sS -o /dev/null \
  -w 'qwencloud probe: http=%{http_code} tls_verify=%{ssl_verify_result}\n' \
  --max-time 15 \
  https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1/models
command -v opencode >/dev/null 2>&1 || echo "opencode: missing (only needed for an agent host)"
```

Expected on the current audited node: no `MISSING` lines for the required/recommended
baseline; the cloud probe reports `http=401 tls_verify=0`; the key is missing;
`opencode` is missing. A rebuilt, deployed `ttdd` and a valid key are still
required for hosted cloud tools.

Actual audit run on 2026-12-17:

```
Qwen Cloud key: MISSING
qwencloud probe: http=401 tls_verify=0
opencode: missing (only needed for an agent host)
```

No required/recommended baseline command was reported missing. The optional
loop was added after the post-audit installation; all optional commands are
present as of the 2026-12-17 installation.

## Efficiency and safety notes

- Keep ordinary inference on the four-node ring. Qwen Cloud requests leave
  through the default route (`en1`); do not add a default route over
  Thunderbolt or disturb `en1`.
- Prefer the MacBook as the agent/client host. Running OpenCode or other agents
  on node1 competes with the model's 8 GiB memory budget.
- Use `rg`/`fd` rather than recursive shell searches in agent tool loops; use
  `uv` or per-project JS installs rather than global upgrades.
- Qwen Cloud tools add network latency and provider cost. Use them only when the
  request declares the tool (or the configured cloud model).
- TTDD has no request authentication. While a Qwen Cloud key is configured, keep
  the endpoint loopback/SSH-tunnelled or behind an authenticated proxy; do not
  expose node1's API to an untrusted network.
- Never put the API key in the repository, logs or the OpenCode config. Use the
  process environment/LaunchDaemon environment and a region-appropriate key.
- `opencode` install command, only if node1 is deliberately an agent host:
  `brew install opencode` (system CLI). The repository's client configuration
  remains in `configs/opencode/`.
