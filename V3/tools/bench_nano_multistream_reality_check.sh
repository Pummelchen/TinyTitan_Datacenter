#!/usr/bin/env bash
# 4-Node Multi-Stream Reality-Check Benchmark for Mistral 5 Nano on TTDD:
# - KV Cache: 8-bit Group-64 (`TTDD_NANO_KV_BITS=8` default)
# - Serving Mode: `continuous-four` (production 4-session continuous batching + universal Three-Role Agent prompt)
# - Quality-Loss Tiers: `0%` (default), `1%`, `2%`, `3%`, `4%`, `5%` (`TTDD_NANO_QUALITY_LOSS_PCT=0..5`)
# - Session Loads per Tier: 1 stream, 2 streams, 3 streams, 4 streams — staggered by 15.0 seconds (`0s, +15s, +30s, +45s`)
#   with distinct language-comparison prompts per stream:
#     Stream 1 (+0s):  "difference swift vs c++ in detail in 10 chapters"
#     Stream 2 (+15s): "difference rust vs c99 in detail in 10 chapters"
#     Stream 3 (+30s): "difference python vs c# in detail in 10 chapters"
#     Stream 4 (+45s): "difference go vs java in detail in 10 chapters"

set -euo pipefail

BIN="${TTDD_BENCH_BIN:-$HOME/Downloads/TTDD/bin/ttdd}"
PKG_NAME="models/mistral5nano-fast"
PORT="${TTDD_BENCH_PORT:-18089}"
OUT_DIR="${TTDD_BENCH_OUT:-/tmp/ttdd-reality-check}"
MAX_TOKENS="${TTDD_REALITY_MAX_TOKENS:-448}"
STAGGER_SEC="${TTDD_REALITY_STAGGER_SEC:-15}"
TIERS_LIST="${TTDD_REALITY_TIERS:-0 1 2 3 4 5}"
GREEDY_FLAG="${TTDD_REALITY_GREEDY:-1}"
NODES_SSH=("local" "node2@10.44.12.2" "node3@10.44.23.2" "node4@10.44.41.2")

mkdir -p "$OUT_DIR"

run_on_node() {
    local idx="$1"
    local cmd="$2"
    if [[ "${NODES_SSH[$idx]}" == "local" ]]; then
        bash -c "$cmd"
    else
        ssh -o BatchMode=yes -o ConnectTimeout=5 "${NODES_SSH[$idx]}" "$cmd"
    fi
}

stop_bench_ranks() {
    for idx in 0 1 2 3; do
        run_on_node "$idx" "pkill -f 'ttdd.*--port $PORT' >/dev/null 2>&1 || pkill -f '/tmp/reality-ttdd' >/dev/null 2>&1 || true"
    done
    sleep 1
}

read_swaps() {
    local swaps=""
    for idx in 0 1 2 3; do
        local sw
        sw=$(run_on_node "$idx" "vm_stat | awk '/Swapouts:/ { gsub(/\\./, \"\", \$2); print \$2 }'")
        swaps+="${swaps:+,}${sw}"
    done
    echo "$swaps"
}

run_tier() {
    local pct="$1"
    stop_bench_ranks
    local sw_before
    sw_before=$(read_swaps)

    echo "================================================================================"
    echo "[TIER ${pct}%] Booting 4-node continuous-four cluster (KV=8-bit, max_tokens=${MAX_TOKENS} [0=unlimited], greedy=${GREEDY_FLAG}, stagger=${STAGGER_SEC}s)"

    for rank in 1 2 3 0; do
        local log_path="/tmp/reality_loss${pct}_r${rank}.log"
        local greedy_env=""
        if [[ "$GREEDY_FLAG" == "1" ]]; then
            greedy_env="MISTRAL_SERVE_DIAGNOSTIC_GREEDY=1"
        fi
        local launch_cmd="cd \$HOME/Downloads/TTDD && ( nohup env TTDD_NANO_QUALITY_LOSS_PCT=${pct} TTDD_NANO_KV_BITS=8 $greedy_env $BIN serve --engine mistral --mistral-serving continuous-four --packages \"\$HOME/Downloads/TTDD/$PKG_NAME\" --rank $rank --port $PORT --host 127.0.0.1 >$log_path 2>&1 </dev/null & )"
        run_on_node "$rank" "$launch_cmd"
    done

    local ready=0
    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 1
    done
    if [[ "$ready" != "1" ]]; then
        echo "ERROR: Tier ${pct}% failed to reach /v1/models readiness!" >&2
        tail -n 30 "/tmp/reality_loss${pct}_r0.log" >&2 || true
        stop_bench_ranks
        exit 1
    fi

    local sw_boot
    sw_boot=$(read_swaps)
    local eng_line
    eng_line=$(grep -E "\[nano-engine" "/tmp/reality_loss${pct}_r0.log" | tail -n 1 || true)
    echo "  $eng_line"
    echo "  SWAPOUTS(r0..r3) before=$sw_before -> boot=$sw_boot"

    # Prime the immortal 2,048-token Three-Role Agent Architecture system prompt snapshot ONCE after server boot
    # (matching a live running TTDD server after startup, so the 15s stream stagger tests steady-state multi-user arrivals):
    python3 - "$PORT" "$OUT_DIR/tier${pct}_prime.json" <<'PY'
import json, sys, time, urllib.request
port, out_path = int(sys.argv[1]), sys.argv[2]
payload = json.dumps({
    "model": "mistral-5-nano",
    "messages": [{"role": "user", "content": "OK"}],
    "max_tokens": 1,
    "temperature": 0.0,
    "seed": 42,
    "stream": False,
}).encode("utf-8")
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=payload,
    headers={"Content-Type": "application/json"},
)
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=300) as resp:
    body = json.loads(resp.read().decode("utf-8"))
dt = time.perf_counter() - t0
with open(out_path, "w") as f:
    json.dump({"prime_s": round(dt, 3), "usage": body.get("usage", {})}, f, indent=2)
print(f"  [prime 2,048-tok system snapshot] {dt:.2f}s usage={body.get('usage', {})}")
PY

    for n_streams in 1 2 3 4; do
        local sw_pre
        sw_pre=$(read_swaps)
        python3 - "$PORT" "$pct" "$n_streams" "$MAX_TOKENS" "$STAGGER_SEC" "$OUT_DIR" <<'PY'
import hashlib, json, statistics, sys, threading, time, urllib.request

port = int(sys.argv[1])
pct = int(sys.argv[2])
n_streams = int(sys.argv[3])
max_tokens = int(sys.argv[4])
stagger_sec = float(sys.argv[5])
out_dir = sys.argv[6]

PROMPTS = [
    ("swift_vs_cpp", "difference swift vs c++ in detail in 10 chapters"),
    ("rust_vs_c99", "difference rust vs c99 in detail in 10 chapters"),
    ("python_vs_csharp", "difference python vs c# in detail in 10 chapters"),
    ("go_vs_java", "difference go vs java in detail in 10 chapters"),
]

t_wave0 = time.perf_counter()
results = [None] * n_streams

def worker(idx: int):
    delay = idx * stagger_sec
    target_start = t_wave0 + delay
    rem = target_start - time.perf_counter()
    if rem > 0:
        time.sleep(rem)
    pair_id, prompt_text = PROMPTS[idx]
    req_body = {
        "model": "mistral-5-nano",
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if max_tokens > 0:
        req_body["max_tokens"] = max_tokens
    payload = json.dumps(req_body).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t_send = time.perf_counter()
    t_first = None
    event_times = []
    reason_parts = []
    content_parts = []
    prompt_toks = 0
    comp_toks = 0
    cached_toks = 0
    finish_reason = None
    aborted_loop = False
    rolling_tail = ""
    err_msg = None
    try:
        with urllib.request.urlopen(req, timeout=14400) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage"):
                    u = obj["usage"]
                    prompt_toks = u.get("prompt_tokens", prompt_toks)
                    comp_toks = u.get("completion_tokens", comp_toks)
                    cached_toks = (u.get("prompt_tokens_details") or {}).get("cached_tokens", cached_toks)
                choices = obj.get("choices") or []
                if choices:
                    if choices[0].get("finish_reason"):
                        finish_reason = choices[0]["finish_reason"]
                    delta = choices[0].get("delta") or {}
                    r_txt = delta.get("reasoning_content") or ""
                    c_txt = delta.get("content") or ""
                    if r_txt or c_txt:
                        now = time.perf_counter()
                        if t_first is None:
                            t_first = now
                        event_times.append(now)
                        if r_txt:
                            reason_parts.append(r_txt)
                        if c_txt:
                            content_parts.append(c_txt)
                        # Safety circuit-breaker ONLY for true infinite repetition loops in unlimited mode:
                        if max_tokens <= 0:
                            rolling_tail = (rolling_tail + r_txt + c_txt)[-4000:]
                            if len(rolling_tail) >= 1600:
                                probe = rolling_tail[-200:]
                                if rolling_tail.count(probe) >= 6:
                                    aborted_loop = True
                                    finish_reason = "degenerate_loop_aborted"
                                    break
    except Exception as exc:
        err_msg = str(exc)
    t_end = time.perf_counter()
    reason_str = "".join(reason_parts)
    content_str = "".join(content_parts)
    full_str = reason_str + ("\n---\n" + content_str if content_str else "")
    sha16 = hashlib.sha256(full_str.encode("utf-8")).hexdigest()[:16]
    ttft_s = (t_first - t_send) if t_first else (t_end - t_send)
    dec_win = max(1e-6, t_end - (t_first or t_send))
    eff_comp = comp_toks if comp_toks > 0 else len(event_times)
    dec_tps = max(0, eff_comp - 1) / dec_win if eff_comp > 1 else 0.0
    max_itl = 0.0
    if len(event_times) >= 2:
        max_itl = max(event_times[i] - event_times[i - 1] for i in range(1, len(event_times)))
    import re as _re
    chapter_matches = len(_re.findall(r"(?im)(?:^#+\s*chapter\b|\bchapter\s+(?:[1-9]|10|one|two|three|four|five|six|seven|eight|nine|ten)\b)", content_str))
    results[idx] = {
        "stream_index": idx + 1,
        "pair_id": pair_id,
        "prompt": prompt_text,
        "scheduled_delay_s": round(delay, 2),
        "actual_start_s": round(t_send - t_wave0, 3),
        "first_token_s": round((t_first - t_wave0) if t_first else (t_end - t_wave0), 3),
        "end_s": round(t_end - t_wave0, 3),
        "ttft_s": round(ttft_s, 3),
        "prompt_tokens": prompt_toks,
        "cached_tokens": cached_toks,
        "completion_tokens": eff_comp,
        "finish_reason": finish_reason,
        "aborted_loop": aborted_loop,
        "chapter_mentions": chapter_matches,
        "decode_tok_s": round(dec_tps, 2),
        "max_itl_s": round(max_itl, 3),
        "sha16": sha16,
        "reasoning_chars": len(reason_str),
        "content_chars": len(content_str),
        "reasoning_text": reason_str,
        "content_text": content_str,
        "text": full_str,
        "rel_event_times": [round(t - t_wave0, 4) for t in event_times],
        "error": err_msg,
    }

threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_streams)]
for th in threads:
    th.start()
for th in threads:
    th.join()

t_wave_end = time.perf_counter() - t_wave0
total_comp = sum(r["completion_tokens"] for r in results)
first_decode_t = min(r["first_token_s"] for r in results)
last_end_t = max(r["end_s"] for r in results)
wave_agg_tps = total_comp / max(1e-6, last_end_t - first_decode_t)

# Exact Peak-Concurrency (`D == n_streams`) Overlap Window:
# `[max(first_token_s), min(end_s)]` is the exact time interval where ALL `n_streams` sessions are simultaneously decoding!
ov_start = max(r["first_token_s"] for r in results)
ov_end = min(r["end_s"] for r in results)
ov_dur = max(0.0, ov_end - ov_start)
ov_tokens = 0
if ov_dur >= 1.0:
    for r in results:
        # Approximate tokens strictly inside (ov_start, ov_end] using exact SSE chunk timestamps scaled by tokens/events:
        ev = r["rel_event_times"]
        scale = (r["completion_tokens"] / len(ev)) if ev else 1.0
        in_win = sum(1 for t in ev if ov_start < t <= ov_end)
        ov_tokens += in_win * scale
    peak_d_tps = ov_tokens / ov_dur
else:
    peak_d_tps = wave_agg_tps

per_user_mean = statistics.mean(r["decode_tok_s"] for r in results)
ttft_s1 = results[0]["ttft_s"]
ttft_arriving = statistics.mean(r["ttft_s"] for r in results[1:]) if n_streams > 1 else ttft_s1
ttft_newest = results[-1]["ttft_s"]
max_pause = max(r["max_itl_s"] for r in results)

summary = {
    "loss_pct": pct,
    "n_streams": n_streams,
    "max_tokens_per_stream": max_tokens,
    "stagger_sec": stagger_sec,
    "total_completion_tokens": total_comp,
    "wave_wall_s": round(t_wave_end, 2),
    "s1_ttft_s": round(ttft_s1, 3),
    "arriving_mean_ttft_s": round(ttft_arriving, 3),
    "newest_uncached_ttft_s": round(ttft_newest, 3),
    "per_stream_mean_tok_s": round(per_user_mean, 2),
    "wave_aggregate_tok_s": round(wave_agg_tps, 2),
    "overlap_d_window_s": round(ov_dur, 2),
    "peak_concurrent_d_tok_s": round(peak_d_tps, 2),
    "max_itl_pause_s": round(max_pause, 3),
    "streams": [{k: v for k, v in r.items() if k != "rel_event_times"} for r in results],
}
with open(f"{out_dir}/loss{pct}_streams{n_streams}.json", "w") as f:
    json.dump(summary, f, indent=2)

errs = [r["error"] for r in results if r["error"]]
print(
    f"  [loss={pct}% | {n_streams}s] comp={total_comp} wall={t_wave_end:.1f}s | "
    f"TTFT(s1={ttft_s1:.2f}s, new={ttft_newest:.2f}s) | "
    f"perUser={per_user_mean:.2f} tok/s | waveAgg={wave_agg_tps:.2f} tok/s | "
    f"peakD{n_streams}({ov_dur:.1f}s)={peak_d_tps:.2f} tok/s | maxITL={max_pause:.2f}s"
    + (f" ERRORS={errs}" if errs else "")
)
PY
        local sw_post
        sw_post=$(read_swaps)
        python3 - "$OUT_DIR/loss${pct}_streams${n_streams}.json" "$sw_before" "$sw_boot" "$sw_pre" "$sw_post" "$eng_line" <<'PY'
import json, sys
p, sw0, swb, sw_pre, sw_post, eng = sys.argv[1:]
d = json.load(open(p))
d["swap_before_tier"] = sw0
d["swap_boot_tier"] = swb
d["swap_before_run"] = sw_pre
d["swap_after_run"] = sw_post
d["zero_swap"] = (sw_pre == sw_post) and (sw0 == sw_post)
d["engine_line"] = eng
with open(p, "w") as f:
    json.dump(d, f, indent=2)
PY
        echo "    SWAPOUTS: pre=$sw_pre -> post=$sw_post"
        sleep 2
    done

    stop_bench_ranks
}

for pct in $TIERS_LIST; do
    run_tier "$pct"
done

# Print Consolidated Reality-Check Tables (Throughput, Latency, Quality Similarity vs 0%, and Zero-Swap):
python3 - "$OUT_DIR" <<'PY'
import difflib, json, os, re, statistics, sys

out_dir = sys.argv[1]

def load_cell(pct, ns):
    p = os.path.join(out_dir, f"loss{pct}_streams{ns}.json")
    return json.load(open(p)) if os.path.exists(p) else None

# Build 0% reference texts per language pair (`swift_vs_cpp`, `rust_vs_c99`, `python_vs_csharp`, `go_vs_java`):
ref0_by_pair = {}
c0_4 = load_cell(0, 4)
if c0_4:
    for s in c0_4["streams"]:
        ref0_by_pair[s["pair_id"]] = s["text"]
c0_1 = load_cell(0, 1)
if c0_1 and "swift_vs_cpp" not in ref0_by_pair:
    ref0_by_pair["swift_vs_cpp"] = c0_1["streams"][0]["text"]

def has_loop_degeneracy(txt: str) -> bool:
    # Flag if any 40-char substring repeats >= 5 times consecutively/densely:
    if len(txt) < 200:
        return True
    for step in range(0, len(txt) - 200, 40):
        frag = txt[step:step + 40]
        if txt.count(frag) >= 6:
            return True
    return False

print("\n==================== MULTI-STREAM REALITY CHECK (KV=8-BIT, 15s STAGGER, 0%..5% x 1..4 STREAMS) ====================")
print("| Loss | Streams | Tok/User | Stops | Chapters | New TTFT (s) | Per-User (tok/s) | Wave Agg (tok/s) | Peak D=N Overlap (tok/s) | Sim vs 0% | Loop? | Zero Swap |")
print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
replies_dir = os.path.join(out_dir, "full_replies_md")
os.makedirs(replies_dir, exist_ok=True)

for pct in range(0, 6):
    for ns in (1, 2, 3, 4):
        cell = load_cell(pct, ns)
        if not cell:
            continue
        sims = []
        prefixes = []
        degen = False
        stops = 0
        chaps = []
        toks = []
        for s in cell["streams"]:
            txt = s["text"]
            toks.append(s["completion_tokens"])
            chaps.append(s.get("chapter_mentions", 0))
            if s.get("finish_reason") == "stop":
                stops += 1
            if s.get("aborted_loop") or has_loop_degeneracy(txt):
                degen = True
            # Save full untruncated session reply to Markdown for direct inspection:
            md_path = os.path.join(replies_dir, f"loss{pct}_streams{ns}_s{s['stream_index']}_{s['pair_id']}.md")
            with open(md_path, "w") as mf:
                mf.write(
                    f"# Loss {pct}% | {ns}-Stream Load | Stream {s['stream_index']} ({s['pair_id']})\n\n"
                    f"- **Prompt:** `{s['prompt']}`\n"
                    f"- **Completion Tokens:** `{s['completion_tokens']}` (`finish_reason={s.get('finish_reason')}`)\n"
                    f"- **TTFT:** `{s['ttft_s']} s` | **Decode:** `{s['decode_tok_s']} tok/s`\n"
                    f"- **Reasoning Chars:** `{s.get('reasoning_chars', 0)}` | **Answer Chars:** `{s.get('content_chars', 0)}` | **Chapter Mentions:** `{s.get('chapter_mentions', 0)}`\n\n"
                    f"## Reasoning (`[THINK]`)\n\n{s.get('reasoning_text', '')}\n\n"
                    f"## Final Reply\n\n{s.get('content_text', '')}\n"
                )
            ref = ref0_by_pair.get(s["pair_id"])
            if ref:
                if pct == 0 and ns == 4:
                    sims.append(100.0)
                    prefixes.append(len(txt))
                else:
                    sims.append(100.0 * difflib.SequenceMatcher(None, ref, txt).ratio())
                    common = 0
                    for a, b in zip(ref, txt):
                        if a != b:
                            break
                        common += 1
                    prefixes.append(common)
        sim_str = f"{statistics.mean(sims):.1f}% ({int(statistics.mean(prefixes))}c)" if sims else "-"
        new_str = f"{cell.get('newest_uncached_ttft_s', cell['arriving_mean_ttft_s']):.2f}" if ns > 1 else f"{cell['s1_ttft_s']:.2f}"
        ov_str = f"{cell['peak_concurrent_d_tok_s']:.2f} ({cell['overlap_d_window_s']:.0f}s)"
        tok_mean = int(round(statistics.mean(toks))) if toks else 0
        chap_mean = statistics.mean(chaps) if chaps else 0.0
        print(
            f"| {pct}% | {ns} | {tok_mean} | {stops}/{ns} | {chap_mean:.1f} | {new_str} | "
            f"{cell['per_stream_mean_tok_s']:.2f} | {cell['wave_aggregate_tok_s']:.2f} | "
            f"{ov_str} | {sim_str} | {'YES' if degen else 'No'} | {cell['zero_swap']} |"
        )
PY
