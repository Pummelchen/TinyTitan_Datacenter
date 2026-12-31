# ShinkaEvolve Handover Prompt — TTDD V3 with Dual LLM Providers

You are taking over the **ShinkaEvolve** setup in `~/Downloads/TinyTitan_Datacenter` for TTDD V3 evolution. This is the single consolidated handover prompt covering both switchable LLM providers and the TTDD/Shinka operational facts.

**The two LLM providers (read this first):**

1. **Option 1 — Colab G4 Mistral 5 Nano:** Mistral 5 Nano on a manually started **Colab G4** runtime, reached over **Tailscale** through the OpenCode gateway (current URL is read dynamically from `~/.config/opencode/opencode.jsonc` → `colab-mistral` → `baseURL`). Model ID: `mistral-nano`; context 1,048,576 tokens; 90% session budget 943,718 tokens.
2. **Option 2 — Local Unsloth Studio:** `dendriteholdings/Ingot-VIII-35B` (4-bit-quantized Qwen4 35B A3B; only quantization differs from upstream) at `http://127.0.0.1:8888/v1`. Hard loaded context **131,072 tokens**; hard session rule **90% of 131,072 = 117,964 tokens total** (prompt + completion + template overhead). No client-side generation timeout.

**Simple user switch (both directions):**

```bash
cd ~/Downloads/TinyTitan_Datacenter
./shinka_switch status      # show active provider, limits, endpoint reachability, proxy/session
./shinka_switch unsloth     # Option 2: local Unsloth Studio
./shinka_switch nano        # Option 1: Colab G4 Mistral 5 Nano over Tailscale
```

All Shinka chat/repair/summary calls must go through the context-safe proxy at `http://127.0.0.1:8899/v1`; never point Shinka directly at `127.0.0.1:8888` or the Colab gateway. The sections below are the complete handover: Section 1 covers provider switching, context policy, sessions/handover, validation and troubleshooting; Sections 2–6 cover TTDD build mechanics, cluster topology, mutable engine boundaries, baseline telemetry and the crash/swap graveyard.

---

## Section 1 — LLM Providers: Colab G4 Nano (Option 1) & Unsloth Local (Option 2)

You are taking over the **ShinkaEvolve** setup in `~/Downloads/TinyTitan_Datacenter` for TTDD V3 evolution. Your job is to keep Shinka working smoothly and error-free with **two switchable LLM providers**:

1. **Option 1 — Nano:** Mistral 5 Nano on a **Colab G4** runtime, reached over **Tailscale** through the OpenCode gateway.
2. **Option 2 — Unsloth:** the local **Unsloth Studio** model `dendriteholdings/Ingot-VIII-35B` (4-bit-quantized Qwen4 35B A3B; only quantization differs from the original model). It has a **hard 131,072-token context window**.

This single handover prompt covers both LLM providers and the TTDD V3 operational facts in Sections 2–6. Start with this section; both provider options are defined here.

---

### Hard rules

- **Never allocate, replace, restart, or stop a Colab GPU yourself.** GPU allocation is human-only. G4 is primary, H100 backup only, **A100 is forbidden**. Do not touch running instances or Nano services unless the user explicitly asks.
- **Never print, log, or commit secrets:** `~/.config/opencode/mistral-gateway-key`, `~/Downloads/Colab/.secrets/*`, `shinka_task/.env` values (API keys), or Tailscale auth keys. Read keys via files/`$()` only.
- **Do not run or start Shinka evolution/autopilot jobs unless the user asks.** This handover is about operating the LLM plumbing safely.
- **Never let an Unsloth request exceed the 90% session rule:** 90% of 131,072 = **117,964 tokens total** (prompt + completion + template overhead). The proxy enforces this; do not bypass it by editing `.env` URLs to point directly at `127.0.0.1:8888`.
- **Do not impose client-side timeouts on Unsloth generation.** Local prefill/decode can be very slow; the proxy uses `request_timeout=None` for Unsloth and Shinka uses a 7-day timeout.
- Keep changes made by `shinka_switch` in sync; do not hand-edit `.env` model/URL settings unless diagnosing.

---

### Where everything is

- Repo root: `/Users/andreborchert/Downloads/TinyTitan_Datacenter`
- Shinka task dir: `shinka_task/`
- `./shinka_switch` — simple user switch at repo root (`status | unsloth | nano`)
- `shinka_task/shinka_switch.py` — switch implementation (updates state, `.env`, YAML, restarts/verifies proxy)
- `shinka_task/provider_config.py` — provider profiles, dynamic OpenCode/Tailscale URL resolution, context probing, 90% budget math
- `shinka_task/context_proxy.py` — **required** context-safe OpenAI-compatible proxy on `http://127.0.0.1:8899/v1`
- `shinka_task/proxy_control.py` — start/verify/restart helper for the proxy
- `shinka_task/autopilot.py` — supervisor; verifies embeddings/proxy/active provider, writes YAML from active provider
- `shinka_task/evaluate.py` — evaluator; compiler-repair LLM calls go through the proxy with capped snippets
- `shinka_task/logs/provider_state.json` — active provider state (no secrets; gitignored)
- `shinka_task/logs/sessions/` — per-provider logical LLM session state + handover documents
- `shinka_task/context_proxy.pid` — running proxy PID
- `shinka_task/logs/context_proxy.log` — proxy log (one line per request with token counts/provider/session)
- `shinka_task/.env` — secrets + active provider env (gitignored; mode 600)
- `shinka_task/shinka_overnight.yaml` — generated/updated Shinka config (gitignored; points to proxy model spec `local/<model>@http://127.0.0.1:8899/v1`)

OpenCode config (source of truth for the Nano URL): `~/.config/opencode/opencode.jsonc`, provider block `colab-mistral` → `baseURL` (e.g. `http://<colab-tailscale-ip>:8001/v1`). Nano gateway key file: `~/.config/opencode/mistral-gateway-key`.

---

### Provider profiles and context rules

| | Option 2 — Unsloth (local) | Option 1 — Colab G4 Nano |
|---|---|---|
| Switch command | `./shinka_switch unsloth` | `./shinka_switch nano` |
| Upstream | `http://127.0.0.1:8888/v1` | OpenCode `colab-mistral` baseURL (Tailscale) |
| Model ID | `dendriteholdings/Ingot-VIII-35B` | `mistral-nano` |
| Context window | **131,072** loaded (server reports `context_length`) | **1,048,576** |
| 90% session budget | **117,964 tokens** (prompt+completion) | **943,718 tokens** |
| Prompt budget (worst case) | 108,748 tokens (8,192 reserve + 1,024 template) | 933,478 tokens (8,192 + 2,048) |
| Generation timeout | **none/unlimited** | 7,200 s |
| Auth | `.env` `LOCAL_LLM_API_KEY` | `~/.config/opencode/mistral-gateway-key` (file read by proxy) |

- `provider_config.resolve_profile()` probes Unsloth `/v1/models` and uses `min(configured_context, server_context_length)`, so if Unsloth restarts with a smaller context, the budget auto-shrinks.
- Unsloth's real tokenizer is at root `http://127.0.0.1:8888/tokenize` (NOT `/v1/tokenize`, which returns 405). The proxy uses exact tokenization with a conservative 2.2 chars/token fallback.
- For Unsloth the proxy sets `enable_thinking=False`, `reasoning_effort="none"` so Qwen reasoning does not consume output tokens or break patch formatting. For Nano it does not force llama.cpp-only fields.
- Chat calls are **serialized per provider** in the proxy (`upstream_lock`) because Unsloth uses unified KV cache (`--parallel 4 --kv-unified`); never bypass the proxy for chat.
- Embeddings stay on local Unsloth Studio `http://127.0.0.1:8888/v1` (`local/bge-small-en-v1.5@http://127.0.0.1:8888/v1`). **Keep Unsloth Studio running even while using Nano**, otherwise Shinka embedding calls fail.

---

### Standard workflow for a new AI

#### 1) Inspect current state (read-only)

```bash
cd ~/Downloads/TinyTitan_Datacenter
./shinka_switch status
```

Healthy status shows:
- active provider + endpoint reachability
- `Context window: 131072 tokens (loaded server reports 131072)` for Unsloth
- `Session rule: 90% of context = 117964 tokens`
- `Request timeout: none (unlimited)` for Unsloth
- proxy running with `policy=shinka-context-policy-v1` and current provider/session id

Check proxy health directly:

```bash
curl -sS http://127.0.0.1:8899/health | python3 -m json.tool
```

#### 2) Switch provider (normal user operation)

```bash
./shinka_switch unsloth    # local Unsloth only
./shinka_switch nano       # Colab G4 Mistral 5 Nano over Tailscale
```

What the switch does:
- writes `logs/provider_state.json`
- updates `shinka_task/.env` (`SHINKA_PROVIDER`, `SHINKA_CONTEXT_MAX_TOKENS`, `SHINKA_SESSION_UTILIZATION`, active model/base URL, 7-day LLM timeouts)
- updates `shinka_task/shinka_overnight.yaml` model entries to `local/<active-model>@http://127.0.0.1:8899/v1`
- checks endpoint reachability (warns if offline but still configures)
- starts/restarts the proxy if needed

The running proxy reads the active provider per request, so a switch takes effect on the next Shinka request. If switching to `nano` while G4 is offline, status warns `Endpoint UNREACHABLE`; start/recover the G4 runtime manually (human), wait for OpenCode `colab-mistral` baseURL to be updated, then switch to nano. **Do not use T4 or A100.**

If Unsloth Studio is not running, start it (user-owned app) before using `unsloth` or embeddings. Never start/stop/restart Unsloth's llama-server from scripts here.

#### 3) Validate proxy behavior before a real evolution run

```bash
cd ~/Downloads/TinyTitan_Datacenter
# Tiny live test (fast)
.venv-shinka/bin/python - <<'PY'
import requests
r=requests.post('http://127.0.0.1:8899/v1/chat/completions',json={
  'model':'local/test@http://127.0.0.1:8899/v1',
  'messages':[{'role':'system','content':'test'},{'role':'user','content':'Reply OK.'}],
  'max_tokens':4,'temperature':0}, timeout=None)
print(r.status_code, r.json()['choices'][0]['message'].get('content'))
PY
```

Check the last log line has `provider=unsloth` (or nano), `original_tokens`, `fitted_tokens`, `session_budget=117964`, and `status=200`.

#### 4) Run Shinka using the active provider

- Use `autopilot.py` (it calls `ensure_embed_server()`, `ensure_context_proxy()`, `ensure_provider_ready()` before launching). `autopilot.py` loads `shinka_task/.env` and sets `SHINKA_LLM_TIMEOUT=604800`.
- If launching `shinka_run` manually from repo root, ensure env vars from `shinka_task/.env` are exported first (Shinka loads `.env` only from its launch directory).
- Do not modify `shinka_task/shinka_overnight.yaml` model URLs directly; `shinka_switch` and `autopilot.write_config()` own those fields.

---

### How context safety works (do not break it)

`context_proxy.py` enforces `shinka-context-policy-v1`:

1. Before every chat request it resolves the active profile and computes:
   - `session_budget = floor(context_window * 0.90)` (Unsloth: 117,964; Nano: 943,718)
   - `prompt_budget = session_budget - output_reserve - template_overhead`
2. If the prompt is over budget, it **auto-compacts**: replaces genome containers with a rotating subset of complete files fitting the budget, plus an omitted-file index header. It records exact token counts.
3. Requests are sent with `max_tokens` clamped so prompt + completion + template never exceeds the 90% session budget.
4. If the upstream still returns a context error (`Message too long`, `exceeds ... context window`, etc.), the proxy:
   - writes a handover document under `shinka_task/logs/sessions/<provider>-session-<N>-handover.md` and `-latest-handover.md`
   - increments the logical session (`session_id`)
   - retries with tighter budget factors (0.72, 0.52, 0.36 of prompt budget)
   - logs `context-overflow` and never lets the 400 context error reach Shinka
5. Each response updates `logs/sessions/<provider>.json` with request/compaction counts and actual token usage.

If a test/mock needs to force a context error, return HTTP 400 with a message matching the patterns above; expect a new session id and handover file, not a failed Shinka proposal.

---

### Auditing Unsloth compatibility (what was verified)

- `/v1/models` shows `context_length: 131072` (the actual loaded `-c 131072`); larger `native_context_length`/`vram_fit_context_length` fields are informational only — do not raise the budget above 131,072.
- Token-count accuracy: a live 13.8k-token proxy request produced `original_tokens=13824` vs Unsloth `prompt_tokens=13820` (+4 conservative tokens), status 200.
- The model has no internal modifications besides 4-bit quantization; Shinka uses it as a standard OpenAI-compatible local model. No special model-internal hooks are required.
- Unsloth can be slow: a 13.8k-token prompt took ~65 s on this M2; a full ~112k prompt can take ~8–9 min. The proxy has **no timeout** for Unsloth chat/tokenize/embeddings, and Shinka timeout is 604,800 s, so slow generations wait instead of retrying/timing out.
- The proxy serializes chat requests to protect the single unified KV cache; do not run a second chat client directly against `127.0.0.1:8888` during Shinka operation.

---

### Troubleshooting

| Symptom | Check / action |
|---|---|
| `./shinka_switch status` says Proxy not running | Run `./shinka_switch unsloth` (or nano) or restart via `shinka_task/proxy_control.ensure_proxy(force=True)`. Check `shinka_task/logs/context_proxy.log`. |
| Unsloth endpoint unreachable | Ensure Unsloth Studio is running; check `curl -H "Authorization: Bearer <key>" http://127.0.0.1:8888/v1/models` without printing key. |
| Nano endpoint unreachable | G4 runtime offline or OpenCode baseURL stale. Human must start/recover G4; verify `~/.config/opencode/opencode.jsonc` `colab-mistral` baseURL and `tailscale status \| grep colab-mistral-nano`. Do not allocate GPU yourself. |
| `Message too long ... exceeds context window` appears in Shinka logs | It should be impossible via proxy. Check that YAML/logs point to `http://127.0.0.1:8899/v1`, not `8888`. Check proxy health `policy_version=shinka-context-policy-v1` and log for `context-overflow` + handover; report findings. |
| Proxy stuck/slow | Expected for Unsloth long prefill; inspect `context_proxy.log` for last progress and `ps` for proxy PID. Do not kill Unsloth Studio; if proxy needs restart, use `proxy_control` (kills only PID in `context_proxy.pid`). |
| Token counts drift / context shrinks | `./shinka_switch status` shows loaded server context; provider_config probes `/v1/models` every 60 s and caps at `min(configured, server)`. |
| Spotting an old/handover session | Read `shinka_task/logs/sessions/<provider>.json` and `<provider>-latest-handover.md`. |
| Need to switch mid-run | `./shinka_switch <provider>` writes state; running proxy uses new profile on the next request. Existing in-flight request finishes with its old provider. |

---

### Do not do these

- Do not point `shinka_overnight.yaml` model specs directly at `127.0.0.1:8888` or at the Colab gateway; always use the proxy `http://127.0.0.1:8899/v1`.
- Do not change Unsloth's `context_length`/`-c` or Nano `max_model_len` to bypass budgets.
- Do not edit installed `shinka` package `local_openai.py` unless absolutely necessary; proxy/config layer handles context/retries/switching.
- Do not print secrets or paste gateway keys/API keys into chat, logs, or commits.
- Do not allocate/stop Colab runtimes or touch T4/A100; ask the human for G4/H100.

---

### Quick command summary

```bash
cd ~/Downloads/TinyTitan_Datacenter
./shinka_switch status
./shinka_switch unsloth
./shinka_switch nano
curl -sS http://127.0.0.1:8899/health | python3 -m json.tool
tail -20 shinka_task/logs/context_proxy.log
cat shinka_task/logs/sessions/unsloth.json
cat shinka_task/logs/sessions/unsloth-latest-handover.md
```

---

## Section 2 — Build & Packaging Mechanics

- Repository path (MacBook): `/Users/andreborchert/Downloads/TinyTitan_Datacenter`; git branch at handover: `shinka-baseline`, HEAD `fdf88233` (parent `4308baa3`).
- Node1 build mirror: `/Users/node1/Downloads/TTDD/src-v2/` (full Swift package tree; edits are synced from MacBook before building).
- Toolchain: Swift 6.4.4, macOS 27.3.1 (`arm64`), `xcodebuild`/Xcode 27.3 (`/Applications/Xcode.app/Contents/Developer/usr/bin/xctest`), native Apple M2 (`target-cpu apple-m2`).
- `TB4NetC` C sources always compiled with `-O2 -mcpu=apple-m2 -Werror`; Swift with `-O -target-cpu apple-m2 -warnings-as-errors`; CXX with `-O2 -mcpu=apple-m2 -warnings-as-errors` (see `Package.swift`, `tools/build_m2_release.py`).
- Release executable build (verified on node1; 194 s cold LTO):
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift build -c release \
    -Xswiftc -O -Xswiftc -target-cpu -Xswiftc apple-m2 \
    -Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2'
  ```
- Release test-bundle build (verified on node1; ~35–63 s incremental):
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift build -c release --build-tests \
    -Xswiftc -O -Xswiftc -enable-testing -Xswiftc -target-cpu -Xswiftc apple-m2 \
    -Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2'
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && for h in node2 node3 node4; do \
    rsync -az --delete .build/out/Products/Release/TTDDv3Tests.xctest/ \
    $h:~/Downloads/TTDD/src-v2/.build/out/Products/Release/TTDDv3Tests.xctest/; done'
  ```
- Built product locations on every node:
  - `~/Downloads/TTDD/src-v2/.build/out/Products/Release/TTDDv3Tests.xctest/Contents/MacOS/TTDDv3Tests` (28,454,104 B at handover build)
  - `~/Downloads/TTDD/src-v2/.build/out/Products/Release/ttdd`
  - `~/Downloads/TTDD/src-v2/.build/out/Products/Release/ttdd-pack-v3`
  - Production binaries (not rebuilt by the V3 test commands): `~/Downloads/TTDD/bin/ttdd`, `~/Downloads/TTDD/mistral-run/ttdd`; emergency fallback `/bin/ttdd-test` and `mistral-run/ttdd-test` preserved untouched.
- Standard exact-all-MXFP4 4-rank V3 environment (used by probe runs):
  `TTDD_V2_RANK=0..3 TTDD_V2_SKIP_SHA256=1 TTDD_V3_ALL_MXFP4=1 TTDD_V3_BLOCK_WAIT=1 TTDD_V3_SLOT_FLAG_SYNC=1 TTDD_V3_RING_FLAG_SYNC=1 TTDD_V3_CPU_WIDE=1 TTDD_V3_CPU_SHORTCUT=1 TTDD_V3_SPLIT_MOE=1`.
- Hardware-gate tests additionally require `TTDD_V2_HARDWARE=1`; probe gates use `TTDD_V3_PROBE=1` / `TTDD_V3_PROBE_DISTINCT=1` / `TTDD_V3_TREE_PROBE=1`; quality gate uses `TTDD_V3_QUALITY_GATE=1`.
- Optional env switches introduced/verified in working tree: `TTDD_V3_CPU_SHORTCUT_FAST=1`, `TTDD_V3_T2_EXCLUSIVE=1`, `TTDD_V3_PREFETCH_QOS=utility`, `TTDD_V3_T1_HOT_TO_MAIN=1`, `TTDD_V3_PREFETCH_QOS=background`, `TTDD_V3_CPU_SHORTCUT_TASKS=N`, `TTDD_V3_T2_EXTRA_SLOTS=N`, `TTDD_V3_ASYNC_PUMP=1`, `TTDD_V3_EXEC_WORKER=1`, `TTDD_V3_RING_REALTIME=1`, `TTDD_V3_GPU_PROFILE=1`, `TTDD_V2_K0_PROFILE=1`, `TTDD_V2_RING_TRACE=1` (+ `TTDD_V2_RING_TRACE_SKIP=N`).
- Release receipt tool `tools/build_m2_release.py` requires clean git tree on branch `main`, Swift 6.4.4, swiftlint; it writes `bin/ttdd` and `bin/ttdd.build-receipt.json`. Not run at handover (branch is `shinka-baseline`).

## Section 3 — 4x Mac mini M2 Cluster Topology & Execution

- SSH config aliases (`~/.ssh/config`, key `~/.ssh/id_ed25519`, `BatchMode=yes` works):
  | Rank | Alias | Hostname | Tailscale IP | SSH user | Wi-Fi `en1` | TB `en2` | TB `en3` | lo0 alias |
  |---:|---|---|---|---|---|---|---|---|
  | 0 | `node1` | Node1 | `100.121.201.101` | `node1` | `10.43.1.103` | `10.44.12.1` | `10.44.41.1` | `10.44.0.1` |
  | 1 | `node2` | Node2.local | `100.77.238.113` | `node2` | `10.43.1.178` | `10.44.12.2` | `10.44.23.1` | `10.44.0.2` |
  | 2 | `node3` | Node3.local | `100.98.189.37` | `node3` | `10.43.0.41` | `10.44.23.2` | `10.44.34.1` | `10.44.0.3` |
  | 3 | `node4` | Node4.local | `100.116.130.45` | `node4` | `10.43.0.129` | `10.44.41.2` | `10.44.34.2` | `10.44.0.4` |
- Thunderbolt raw-L2 ring links: physical interfaces `en2`/`en3`, MTU 65500, `/30` subnets:
  `node1 en2 10.44.12.1 ↔ node2 en2 10.44.12.2`; `node2 en3 10.44.23.1 ↔ node3 en2 10.44.23.2`; `node3 en3 10.44.34.1 ↔ node4 en3 10.44.34.2`; `node4 en2 10.44.41.2 ↔ node1 en3 10.44.41.1`.
  Raw L2 path uses `/dev/bpf*` (`crw-rw-rw-`, mode 666), EtherType `0x88B5`, BPF MAC filter, no TCP/UDP; `V2DistributedModelRunner.defaultRingNextLocalPort = 44560`, `defaultRingPrevLocalPort = 44561`; discovery via `TB4CableDiscovery`/`TB4NetCableDiscovery`. `networksetup` reports a Thunderbolt Bridge (`bridge0`) service on node3 only; node4 also has `en6`/`en7` 169.254.x.x active interfaces. No `~/Downloads/TTDD/tinytitan-ring.sh` exists on any node.
- SSH management traffic runs over Tailscale `utun0` addresses above (Wi-Fi is also active). All project paths on nodes are under `~/Downloads/TTDD`.
- Models on each node:
  - Packed V3/V2 artifact root: `~/Downloads/TTDD/models/mistral5nano-v2/node<rank+1>/` (11 GB/node): `trunk_v2.bin` 1.2G, `experts_hot_v2.bin` 1.8G, `experts_tail_v2.bin` 7.4G, `mtp_experts_v2.bin` 272M, `embed_v2.bin` 204M, `embed_top16k_q8.bin` 51M, `codebooks4d_v2.bin` 232K, `manifest_v2.json` 751K.
  - Source package root: `~/Downloads/TTDD/models/mistral5nano-fast/node<rank+1>/` (15 GB/node): `experts.bin` 11G, `trunk.bin`, `mtp_experts.bin`, `manifest.json`; exact all-MXFP4 mode reads `models/mistral5nano-fast/node<rank+1>/experts.bin`. Root also has `cluster.json`, `metadata/`, `vision/`.
- Runtime/cache files: `~/Downloads/TTDD/run/v3-kv-rank<rank>/v3-kv-pages.bin` (Tier-3 KV disk page file, 272 MB logical sparse/rank); `~/Downloads/TTDD/run/ttdd-cache/cache.sqlite` (shared `TTDDCacheStore`, prefix snapshots/tries/expert hotness).
- Launch command pattern for 4-rank V3 probe (all four ranks must run concurrently with identical test/env):
  ```bash
  for r in 0 1 2 3; do h=node$((r+1)); ssh -o BatchMode=yes $h "cd ~/Downloads/TTDD/src-v2 && env \
    TTDD_V2_RANK=$r TTDD_V3_PROBE=1 TTDD_V2_SKIP_SHA256=1 TTDD_V3_ALL_MXFP4=1 \
    TTDD_V3_BLOCK_WAIT=1 TTDD_V3_SLOT_FLAG_SYNC=1 TTDD_V3_RING_FLAG_SYNC=1 \
    TTDD_V3_CPU_WIDE=1 TTDD_V3_CPU_SHORTCUT=1 TTDD_V3_SPLIT_MOE=1 \
    TTDD_V3_CPU_SHORTCUT_FAST=1 TTDD_V3_T2_EXCLUSIVE=1 TTDD_V3_PREFETCH_QOS=utility \
    TTDD_V3_PROBE_WARMUP=8 TTDD_V3_PROBE_S1_STEPS=16 TTDD_V3_PROBE_S4_STEPS=8 \
    timeout 300 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest \
    -XCTest TTDDv3Tests.V3PerformanceProbeTests/testV3K0SingleAndFourSessionProbe \
    .build/out/Products/Release/TTDDv3Tests.xctest > /tmp/v3_probe_rank$r.log 2>&1" & done; wait
  ```
  (`run_probe_x.sh` in `/private/var/folders/gd/71hcflq91rj3skfxfh5ldccc0000gn/T/opencode/` implements this pattern for probe/distinct/tree/quality runs.)
- Production launcher `~/Downloads/TTDD/start-ttdd.sh` targets the production Qwen/Mistral-Nano `ttdd serve` service; no `ttdd serve` process is running at handover (`ttdd-watchdog.sh` on node1 and `ttdd-monitor --agent --rank 1/2/3` on nodes 2–4 remain running from prior production setup).
- Exact cleanup sequence for orphaned remote benchmark workers (run after any crash/timeout):
  ```bash
  for h in node1 node2 node3 node4; do
    ssh -o BatchMode=yes $h 'pkill -TERM -f "TTDDv3Tests\.xctest" 2>/dev/null || true; \
      pkill -TERM -f "timeout 300 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest" 2>/dev/null || true; \
      pkill -TERM -f "swift-build" 2>/dev/null || true'
  done
  sleep 2
  for h in node1 node2 node3 node4; do
    ssh -o BatchMode=yes $h 'pkill -KILL -f "TTDDv3Tests\.xctest" 2>/dev/null || true; \
      pkill -KILL -f "timeout 300 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest" 2>/dev/null || true; \
      pkill -KILL -f "swift-build" 2>/dev/null || true; \
      pgrep -fl "xctest|ttdd serve|ttdd-test serve|swift-build" || true'
  done
  ```

## Section 4 — Mutable Engine Boundary vs. Black-Box Invocation

- Compiled V3 engine target (`Package.swift` target `TTDDv3`, path `V3/Sources/TTDDv3/`): all `.swift` files there, including `V2DistributedModelRunner.swift`, `V2MacroBlockExecutor.swift`, `V2MemoryArena.swift`, `V2ArtifactLoader.swift`, `V2S3FIFOExpertCache.swift`, `V2LookaheadStreamer.swift`, `V2NVMeReader.swift`, `V2RadixCoWStatePool.swift`, `V2PrefixDiskCache.swift`, `V2PolledRingEngine.swift`, `V2SequentialPrefill.swift`, `V2AdaptiveWaveEngine.swift`, `V2TreeMTPExecutionEngine.swift`, `V2OpenAIServingAdapter.swift`, `V2Formats.swift`, `V2Codecs.swift`.
- Other compiled sources linked into `TTDDv3`/tests:
  - `Sources/TB4NetC/TB4NetMessageChannel.c`, `Sources/TB4NetC/TTDDCPUQ8.c`, `Sources/TB4NetC/include/TB4NetMessageChannel.h` (raw-L2 ring and CPU NEON/Q8 helpers).
  - `Sources/MetalBackendV2/*.swift` (Metal shader sources/kernels incl. `BimodalLatentMoEShaders.swift`, `Q8G32LinearShaders.swift`, `TreeGDPAndSparseMQAShaders.swift`).
  - `Sources/Mistral5Nano/`, `Sources/Core/` (`TTDDCacheStore.swift`, `TTDDExpertHotness.swift`), `Sources/Package/`, `Sources/MetalBackend/`, `Sources/Transport/`, `Sources/TB4Net/`, `Sources/TTDDMemoryBandwidth/`, `Sources/Runtime/`.
  - Packer executable target `TTDDv3Packer` (`V3/Sources/TTDDv3Packer/`, product `ttdd-pack-v3`).
- Non-compiled/reference/immutable boundaries: `Vendor/TB4Net/` (immutable vendored core; do not modify), `V3/V1/`, `V3/V2/`, `V3/docs/`, `V3/tools/`, `legacy/pre-redesign/` (not compiled by root `Package.swift`), `README.md` (human-owned; do not modify). Tests target `TTDDv3Tests` is `V3/Tests/TTDDv3Tests/`. Production `CLI` target imports `TTDDv2`/`TTDDv3` separately; `ttdd serve --engine mistral-v2` invokes `V2ServeCommand` from `Sources/TTDDv2`, not `V3/Sources/TTDDv3`.
- Black-box deterministic inference invocation (no server/stdin CLI for V3; XCTest is the contract):
  - Canonical prompt: `"difference swift vs c++ in detail in 10 chapters"`; tokenization `[1] + tokenizer.encode(prompt)` (12 tokens in S1; S4-distinct prompts token counts 12/12/11/11).
  - S1/S4-fork probe: `TTDDv3Tests.V3PerformanceProbeTests/testV3K0SingleAndFourSessionProbe`, env `TTDD_V3_PROBE=1`, `TTDD_V2_RANK=0..3`, standard exact env above. Output: `[V2-TRACE] {json}` lines on stdout; `{"task":"V3-PROBE-SEQ","seq":[...]}` (S1 then S4), and `{"task":"V3-PROBE","s1_step_ms":...,"s1_tok_s":...,"s4_step_ms":...,"s4_tok_s":...}`; XCTest returns exit 0 on pass, non-zero on assertion/crash. All four ranks must emit identical `seq` for deterministic greedy verification.
  - S4-distinct probe: `TTDDv3Tests.V3PerformanceProbeTests/testV3K0FourSessionDistinctPromptsProbe`, env `TTDD_V3_PROBE_DISTINCT=1`; output `{"task":"V3-PROBE-S4-DISTINCT","s4_step_ms":...,"s4_tok_s":...,"seqs_head":[...]}`.
  - Tree-MTP single-session probe: `TTDDv3Tests.V3PerformanceProbeTests/testV3TreeMTPSingleSessionProbe`, env `TTDD_V3_TREE_PROBE=1`, `TTDD_V3_TREE_PROBE_TOKENS`; output `{"task":"V3-TREE-PROBE",...}`.
  - 2,048-token quality gate: `TTDDv3Tests.V3QualityGateTests/testV3Holdout2048QualityGate`, env `TTDD_V3_QUALITY_GATE=1`; threshold log fields `holdout_tokens`, `ppl_delta_pct`, `greedy_agreement_pct`, `swapouts_delta`, `passed` (documented reference: `ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).
  - 512-token Tree-MTP vs K0 greedy parity: `TTDDv3Tests.V2TreeRejectionSamplerTests/testHardwareFourRank512TokenRealModelGreedyParityGate`, env `TTDD_V2_HARDWARE=1`; emits `{"task":"V2-M4.3","greedy_tokens":512,"greedy_parity":true,...}`.
  - CPU shortcut kernel parity: `TTDDv3Tests.V3CPUShortcutParityTests` (node1-only, prints `V3-CPU-SHORTCUT M=1/2/4 ...`).
- Packer CLI: `ttdd-pack-v3 --mode repack-v2-variant --source-model models/mistral5nano-fast --input-v2 models/mistral5nano-v2 --out models/mistral5nano-v3g --variant G|E --rank R [--verify-slices]` (from `V3/Sources/TTDDv3Packer`).

## Section 5 — Latest Verified Baseline Telemetry

All measurements on 4 nodes (`node1`–`node4`) with release test bundle built from `shinka-baseline` HEAD `fdf88233`, unless noted.

- Full working-build probe, env = standard exact env + `TTDD_V3_CPU_SHORTCUT_FAST=1 TTDD_V3_T2_EXCLUSIVE=1 TTDD_V3_PREFETCH_QOS=utility TTDD_V3_PROBE_WARMUP=8 TTDD_V3_PROBE_S1_STEPS=16 TTDD_V3_PROBE_S4_STEPS=8` (all four ranks identical):
  - S1: **64.84 ms/step, 15.42 tok/s** (`V3-PROBE`).
  - S4 fork/shared route: **87.70 ms/step, 45.61 tok/s aggregate** (`V3-PROBE`).
  - Peak process RSS sampled every 50 ms during run: node1 **5,234,768 KB**, node2 **5,233,728 KB**, node3 **5,232,416 KB**, node4 **5,236,112 KB**.
  - Swapouts during this run: 0 delta (counters stayed node1 2,188,851; node2 173,588; node3 178,680; node4 177,900).
- Short sanity probe (`TTDD_V3_PROBE_WARMUP=8, S1_STEPS=2, S4_STEPS=1`, same fast env): S1 **69.84 ms, 14.32 tok/s**, S4 **81.99 ms, 48.79 tok/s aggregate**; `V3-PROBE-SEQ` on ranks 0–3 identical: S1 `[1274,1633]`, S4 `[1274]`.
- Isolation/floor measurements (same build; env = fast+exclusive+utility unless stated):
  - Pre-ack events (`TTDD_V3_PREACK=1 TTDD_V3_STATIC_DESC=1 TTDD_V3_BYPASS_RESOLVE=1`): S1 **26.47–26.48 ms (37.77 tok/s)**, S4 **53.39–53.43 ms (74.87 tok/s aggregate)**.
  - Pre-ack with GPU shortcut (`TTDD_V3_CPU_SHORTCUT=0 TTDD_V2_SHORTCUT_GEMV=1`): S1 **29.79–29.82 ms (33.55 tok/s)**, S4 **57.75–57.79 ms (69.21 tok/s aggregate)**.
  - Compute-only (`TTDD_V3_COMPUTE_ONLY=1`, no ring/slot events): S1 **37.39–37.42 ms (26.74 tok/s)**, S4 **53.00–53.02 ms (75.45 tok/s aggregate)**.
  - Compute-only stage breakdown (M=1, `TTDD_V3_COMPUTE_BREAKDOWN=1`): full **38.07 ms**; attention **14.54 ms**; dense **1.39 ms**; shortcut **5.64 ms**; routed **5.62 ms**; shared **6.13 ms**; final/lm-head **2.44 ms**.
  - Mock ring no collective (`TTDD_V3_MOCK_RING=1 TTDD_V3_STATIC_DESC=1 TTDD_V3_BYPASS_RESOLVE=1`): S1 **33.45 ms (29.89 tok/s)**, S4 **51.22 ms (78.09 tok/s aggregate)**.
  - Static descriptors/bypass resolve real ring: S1 **49.28 ms (20.29 tok/s)**, S4 **81.95 ms (48.81 tok/s aggregate)**.
  - Derived deltas (real-cache run minus static-floor run): S1 **+15.56 ms**, S4 **+5.75 ms**; static-floor minus mock-ring: S1 **+15.83 ms**, S4 **+30.73 ms**.
- Profiled breakdown (K0_PROFILE, M=4, same fast env, `prof_best` run): `pump_us=75.69 ms`, `ring_collective_us=19.45 ms`, `ring_poll_own_us=41.45 ms`, `ring_cpu_wide_us=3.03 ms`, `slot_worker_resolve_us=11.25 ms`, `slot_cpu_shortcut_us=5.11 ms`, `tail_wait_us=5.19 ms`; cumulative cache counters at end: `t1_dynamic_hits=3976`, `t2_hits=268`, `nvme_misses=1796`, `prefetch_inserts=450`, `prefetch_t2_hits=268`, `prefetch_t2_evictions=257`.
- Prefill hardware gate (`V2SequentialPrefillTests/testHardwareFourRank2048TokenPrefillCachedTTFTAndDecodeITLGate`): not completed on current build. First attempt failed at startup with raw-L2 errors (`status=-3 count=98304 seq=1` ranks 0–2; `status=-4 count=36864 seq=1` rank3). Second attempt started at 01:06:38 UTC on all four ranks and was terminated during cleanup after running ~2 minutes without emitting `V2-M5.1`; no `cold_prefill_tok_s` / `cached_prefix_ttft_ms` / `decode_p99_itl_ms` values were produced. Probe prefill of the 12-token canonical prompt completes on all runs; measured prefill tok/s is not recorded in this handover.

## Section 6 — Confirmed Hardware/OS Crash & Swap Graveyard

- Node memory: `hw.memsize=8,589,934,592 B` (8 GiB), `hw.memsize_usable=8,065,368,064 B`; `iogpu.wired_limit_mb=4480`, `iogpu.wired_lwm_mb=4224`. Idle before load: free pages ~347k–355k (16 KiB pages), wired down ~89k–92k pages.
- V3 arena allocation (exact bytes): wired `MTLBuffer`s sum `4,227,891,200 B = 4,032.03125 MiB` (`trunkBuffer 1,335,885,824 B`, `expertArenaBuffer 2,398,748,672 B`, `stateAndKVBuffer 385,875,968 B`, `scratchRingBuffer 107,380,736 B`); POSIX unwired `822,083,584 B = 784.0 MiB` (`posixTier2Experts 668,467,200 B`, `posixTier2KV 100,139,008 B`, `posixTop16KEmbed 53,477,376 B`); total arena `5,049,974,784 B = 4,816.03125 MiB`.
- Peak process RSS measured on current build: ~`5,232,416–5,236,112 KB` (~`5,110–5,113 MiB`) per node; physical footprint gate documented as `≤5,040 MiB`.
- Confirmed swap history: prior documented baseline counters (2026-12-30 23:45 logs) node1 `2,160,355`, node2 `150,484`, node3 `153,572`, node4 `150,156`; counters at handover node1 `2,188,851`, node2 `173,588`, node3 `178,680`, node4 `177,900` (deltas `+28,496 / +23,104 / +25,108 / +27,744`). Runs executed in between included `TTDD_V3_T2_EXTRA_SLOTS=280` (+234 MiB POSIX), long `K0_PROFILE` runs, and prefill/quality gate attempts; exact run attribution was not isolated. `vm.swapusage` at idle handover: ~102–121 MiB used of 1024 MiB on each node. Documented prior result: adding `+600` Tier-2 HOBBIT slots (~0.5 GB) produced swapouts and slowed S4-distinct to 224 ms; `swapouts_delta == 0` is the required gate on all four nodes.
- CPU→GPU shared-memory spin deadlock: a Metal kernel spinning on a CPU-written `.storageModeShared` `atomic_uint` flag never observed the CPU store (standalone node1 probe `~/Downloads/TTDD/logs/gpu_probe/probe3.swift`: 200M atomic RMW iterations, flag unchanged until timeout; MTP `TTDD_V2_MTP_FLAG_SYNC`/`FLAG_WAIT` hung). CPU→GPU wake in V2/V3 uses `MTLSharedEvent`; GPU→CPU shared flag visibility works (`V3-GPU-FLAG`: seen before completion).
- Raw-L2 failure log: `TB4 raw-L2 AllReduce failed: status=-3 count=98304 seq=1` (WT_ERR_TIMEOUT) on ranks 0–2 and `status=-4 count=36864 seq=1` (WT_ERR_PROTOCOL) on rank3 during `V2SequentialPrefillTests/testHardwareFourRank2048TokenPrefillCachedTTFTAndDecodeITLGate` run at 01:06 UTC. Earlier `status=-3 count=36864 seq=3` occurred once during probe prefill on all ranks; immediate rerun of the same probe succeeded (`handover2`) on all four ranks with identical sequences. `status=-3` also occurred in `TTDD_V3_EXEC_WORKER=1 TTDD_V3_RING_REALTIME=1 TTDD_V3_STATIC_DESC=1 ...` run (`count=36864 seq=3`, SIGTRAP on ranks 0–3).
- `TB4 raw-L2 AllReduce failed: status=-3 count=98304 seq=1` (ranks 0–2) and `status=-4 count=36864 seq=1` (rank3) during the first hardware prefill gate attempt; second hardware prefill gate attempt was terminated by cleanup after ~2 minutes with no result emitted.
- `V2S3FIFOExpertCacheTests` run with default env (without exact-mode env) aborted with SIGTRAP (`Trace/BPT trap: 5`) after `test100KSimulatedEpochsZeroProtectedSlotCollisions` during `testConcurrentDuplicateColdInsertHasOneOwner` / `testEmptyCache...`; no error message captured before signal.
- `V2SequentialPrefillTests` unit tests fail under exact-mode env `TTDD_V3_ALL_MXFP4=1` with byte-size assertions (e.g., `1671168 != 1114112`, `427819008 != 285212672`) because tests expect non-exact HOBBIT byte strides while exact mode sets `hobbitSliceBytes=835,584`; hardware gate then runs.
- MTP flag-sync experimental paths (`TTDD_V2_MTP_FLAG_SYNC`, `TTDD_V2_MTP_FLAG_WAIT`, `TTDD_V2_MTP_FLAG_POLL`) are documented dead ends/hangs on this Metal driver; `TTDD_V2_RING_PARALLEL=1` regressed full probe to 882 ms S1.
