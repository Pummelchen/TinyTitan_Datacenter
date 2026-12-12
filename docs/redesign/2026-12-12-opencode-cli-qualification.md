# OpenCode CLI against the TTDD cluster (2026-12-12)

Status: **the OpenCode CLI runs the canonical prompt end to end against the
four-node cluster with no TTDD-side change.** The client waited out an 8.6-minute
prefill and streamed a 9,750-token answer. Client: OpenCode `v2.5.1`
(`/Applications/OpenCode.app`), provider `ttdd`, model
`ttdd/qwen3.8-flash-next`, deployed binary `d44bf4b0`, source `4a6b4c1c`,
3,392-slot budget.

## Why earlier attempts failed

Three separate causes, only one of which was TTDD:

1. **The client had no body-idle budget set.** The shipped
   `configs/opencode/opencode.jsonc` sets `timeout: false` and
   `headerTimeout: false`, but OpenCode's OpenAI-compatible transport also
   applies a **`chunkTimeout`** (default 120 s in OpenCode's own config). TTDD
   sends no bytes during prefill, so the client aborted at ~5 minutes. The
   provider settings must carry all three: `timeout: false`,
   `headerTimeout: false`, `chunkTimeout: false`. This is a client setting, not
   a TTDD change.
2. **The cluster serves one connection at a time and does not cancel.** After
   the client aborted, TTDD finished the abandoned request; retries then sat in
   the listen backlog and surfaced as `ETIMEDOUT`. Recovery requires a rank
   restart (`pkill -f "bin/ttdd"` on all four nodes), which is also the only way
   to cancel an in-flight generation.
3. **The MacBook to node1 control path is Wi-Fi and drops.** Observed in the
   same session: 0 % packet loss but 6.8–204.8 ms RTT (σ 62 ms) versus
   6.3–35.1 ms (σ 9.1 ms) from node2 to the same host, Tailscale round trips
   near 1 s, and one multi-minute window where node1 answered on the TB4 admin
   path but not on Wi-Fi. `pmset` shows `sleep 0` / `womp 1` / `tcpkeepalive 1`
   on the nodes, so this is link quality, not node sleep.

## Procedure

```bash
# fresh ranks (the only way to clear an abandoned request)
for n in node1 node2 node3 node4; do ssh $n 'pkill -9 -f "bin/ttdd"'; done
for r in 1 2 3; do ssh node$((r+1)) "cd ~/Downloads/TTDD && TTDD_FAST_AUDIT=1 \
  nohup ./bin/ttdd serve --rank $r --packages ~/Downloads/TTDD/models/qwen38-flash-next-hybrid \
  --cache-capacity 3392 --port 8080 > .runtime/serve/rank$r.log 2>&1 < /dev/null &"; done
ssh node1 "cd ~/Downloads/TTDD && TTDD_FAST_AUDIT=1 nohup ./bin/ttdd serve --rank 0 \
  --packages ~/Downloads/TTDD/models/qwen38-flash-next-hybrid --host 0.0.0.0 \
  --cache-capacity 3392 --port 8080 > .runtime/serve/rank0.log 2>&1 < /dev/null &"
# wait for http://10.43.1.103:8080/health == 200 (65 s from launch)

# run from a directory with no repository instructions
mkdir -p /tmp/oc-neutral && cd /tmp/oc-neutral
opencode run --agent plan --archived -m ttdd/qwen3.8-flash-next \
  "difference swift vs c++ in detail in 10 chapters"
```

Run the CLI **outside** the repository. Inside the checkout OpenCode injects
`AGENTS.md` and repository context, and the same prompt is read as a question
about *this repository's* Swift and C++ implementations: it globbed `tools/`,
grepped the prompt, proposed a benchmark plan, and then failed because a
non-interactive run cannot answer a clarifying question.

## Measured

| Phase | Tokens | Time | Rate |
|---|---:|---:|---:|
| Prefill (agent prompt + tool schemas) | 6,571 | 518,925 ms | **12.66 tok/s** |
| Decode | 9,750 | 158.82 ms/token | **6.30 tok/s** |
| End to end | — | 35 min 23 s | — |

A title-generation request ran alongside the session: 510-token prompt,
31,085 ms prefill (16.41 tok/s), 170 tokens at 130.54 ms/token (7.66 tok/s).

The answer: 10 chapters, 2,637 words, 18,011 bytes on stdout, 4 code blocks,
2 tables, no `<think>` leak. Shorter and more prose-dense than the sampled
`2026-12-12-swift-vs-cpp-sampled.txt` answer (9,031 tokens, 31,254 bytes, 36
code blocks); the client did not truncate it (`finish_reason: stop`, rc=0).

## Reading the numbers

Decode is **6.30 tok/s**, not the qualified **11.31–11.37 tok/s**: the qualified
figure is a 128-token prompt with a 32-token window, while this answer is
decoded with thousands of keys in view. The measured context curve is 9.31 tok/s
at 128 tokens down to ~5 tok/s at ≥8 K. Sampling (T = 1.0) adds one 62 K-logit
scan plus a 2 KiB all-gather per token, under 1.5 %.

Prefill is the gating cost for agent clients: **12.66 tok/s** on the GPU path
(`ane_pf=0`), so a 6.5 K-token agent prompt costs 8.6 minutes before the first
byte. This is the M5-4 ANE-prefill gap, now visible from a real client rather
than a synthetic prompt.

## Open limits

- One HTTP connection at a time; `/health` is unavailable while a request runs.
- No client-disconnect cancellation, so an abandoned request still costs a full
  generation and blocks retries until the ranks restart.
- Long prompts are only viable at all because the client now has no idle
  timeout; a Wi-Fi reset during prefill still costs the whole request.
