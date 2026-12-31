# Handover Prompt — ShinkaEvolve with Two LLM Providers (Unsloth local / Colab G4 Nano)

You are taking over the **ShinkaEvolve** setup in `~/Downloads/TinyTitan_Datacenter` for TTDD V3 evolution. Your job is to keep Shinka working smoothly and error-free with **two switchable LLM providers**:

1. **Option 1 — Nano:** Mistral 5 Nano on a **Colab G4** runtime, reached over **Tailscale** through the OpenCode gateway.
2. **Option 2 — Unsloth:** the local **Unsloth Studio** model `dendriteholdings/Ingot-VIII-35B` (4-bit-quantized Qwen4 35B A3B; only quantization differs from the original model). It has a **hard 131,072-token context window**.

Read `shinka_handover.md` (especially Section 0) for the wider TTDD/Shinka context. This prompt focuses on LLM provider handling.

---

## Hard rules

- **Never allocate, replace, restart, or stop a Colab GPU yourself.** GPU allocation is human-only. G4 is primary, H100 backup only, **A100 is forbidden**. Do not touch running instances or Nano services unless the user explicitly asks.
- **Never print, log, or commit secrets:** `~/.config/opencode/mistral-gateway-key`, `~/Downloads/Colab/.secrets/*`, `shinka_task/.env` values (API keys), or Tailscale auth keys. Read keys via files/`$()` only.
- **Do not run or start Shinka evolution/autopilot jobs unless the user asks.** This handover is about operating the LLM plumbing safely.
- **Never let an Unsloth request exceed the 90% session rule:** 90% of 131,072 = **117,964 tokens total** (prompt + completion + template overhead). The proxy enforces this; do not bypass it by editing `.env` URLs to point directly at `127.0.0.1:8888`.
- **Do not impose client-side timeouts on Unsloth generation.** Local prefill/decode can be very slow; the proxy uses `request_timeout=None` for Unsloth and Shinka uses a 7-day timeout.
- Keep changes made by `shinka_switch` in sync; do not hand-edit `.env` model/URL settings unless diagnosing.

---

## Where everything is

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

## Provider profiles and context rules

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

## Standard workflow for a new AI

### 1) Inspect current state (read-only)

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

### 2) Switch provider (normal user operation)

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

### 3) Validate proxy behavior before a real evolution run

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

### 4) Run Shinka using the active provider

- Use `autopilot.py` (it calls `ensure_embed_server()`, `ensure_context_proxy()`, `ensure_provider_ready()` before launching). `autopilot.py` loads `shinka_task/.env` and sets `SHINKA_LLM_TIMEOUT=604800`.
- If launching `shinka_run` manually from repo root, ensure env vars from `shinka_task/.env` are exported first (Shinka loads `.env` only from its launch directory).
- Do not modify `shinka_task/shinka_overnight.yaml` model URLs directly; `shinka_switch` and `autopilot.write_config()` own those fields.

---

## How context safety works (do not break it)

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

## Auditing Unsloth compatibility (what was verified)

- `/v1/models` shows `context_length: 131072` (the actual loaded `-c 131072`); larger `native_context_length`/`vram_fit_context_length` fields are informational only — do not raise the budget above 131,072.
- Token-count accuracy: a live 13.8k-token proxy request produced `original_tokens=13824` vs Unsloth `prompt_tokens=13820` (+4 conservative tokens), status 200.
- The model has no internal modifications besides 4-bit quantization; Shinka uses it as a standard OpenAI-compatible local model. No special model-internal hooks are required.
- Unsloth can be slow: a 13.8k-token prompt took ~65 s on this M2; a full ~112k prompt can take ~8–9 min. The proxy has **no timeout** for Unsloth chat/tokenize/embeddings, and Shinka timeout is 604,800 s, so slow generations wait instead of retrying/timing out.
- The proxy serializes chat requests to protect the single unified KV cache; do not run a second chat client directly against `127.0.0.1:8888` during Shinka operation.

---

## Troubleshooting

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

## Do not do these

- Do not point `shinka_overnight.yaml` model specs directly at `127.0.0.1:8888` or at the Colab gateway; always use the proxy `http://127.0.0.1:8899/v1`.
- Do not change Unsloth's `context_length`/`-c` or Nano `max_model_len` to bypass budgets.
- Do not edit installed `shinka` package `local_openai.py` unless absolutely necessary; proxy/config layer handles context/retries/switching.
- Do not print secrets or paste gateway keys/API keys into chat, logs, or commits.
- Do not allocate/stop Colab runtimes or touch T4/A100; ask the human for G4/H100.

---

## Quick command summary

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
