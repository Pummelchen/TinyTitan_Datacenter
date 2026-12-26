#!/usr/bin/env bash
# Reproducible 4-Node Physical Benchmark Harness for Mistral 5 Nano on TTDD:
# 1) 0% Default Lossless Cold & Warm Single-Session Qualification (`single-stream` & `continuous-four`, `Swapouts == 0`)
# 2) Opt-in 1% / 2% / 3% / 4% / 5% Quality-Loss Operating Ladder (`TTDD_NANO_QUALITY_LOSS_PCT=0..5`)
# 3) Opt-in 16-bit BF16 vs 8-bit (`q8Group64`) vs 4-bit (`q4Group64`) Sparse MQA KV Cache Compression (`TTDD_NANO_KV_BITS=16|8|4` at >2K DCP context)
#
# Run on `node1` inside `~/Downloads/TTDD` (never touches `bin/ttdd-test` or `mistral-run/ttdd-test`!).

set -euo pipefail

BIN="${TTDD_BENCH_BIN:-$HOME/Downloads/TTDD/bin/ttdd}"
PKG_NAME="models/mistral5nano-fast"
PORT="${TTDD_BENCH_PORT:-18089}"
OUT_DIR="${TTDD_BENCH_OUT:-/tmp/ttdd-quality-kv-bench}"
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
        run_on_node "$idx" "pkill -f 'ttdd.*--port $PORT' >/dev/null 2>&1 || pkill -f '/tmp/cold15-ttdd' >/dev/null 2>&1 || true"
    done
    sleep 1
}

read_vm_metrics() {
    local swaps=""
    local decomps=""
    local wireds=""
    for idx in 0 1 2 3; do
        local line
        line=$(run_on_node "$idx" "vm_stat | awk '
            /Swapouts:/ { gsub(/\\./, \"\", \$2); sw=\$2 }
            /Decompressions:/ { gsub(/\\./, \"\", \$2); dc=\$2 }
            /Pages wired down:/ { gsub(/\\./, \"\", \$4); wr=\$4 }
            END { printf \"%s:%s:%s\", sw, dc, wr }'")
        local sw="${line%%:*}"
        local rest="${line#*:}"
        local dc="${rest%%:*}"
        local wr="${rest#*:}"
        swaps+="${swaps:+,}${sw}"
        decomps+="${decomps:+,}${dc}"
        wireds+="${wireds:+,}${wr}"
    done
    echo "${swaps}|${decomps}|${wireds}"
}

run_cluster_case() {
    local label="$1"
    local serving_mode="$2"
    local env_vars="$3"
    local max_tokens="$4"
    local use_prod_sys="$5"
    local run_warm_second="$6"

    stop_bench_ranks
    local vm_before
    vm_before=$(read_vm_metrics)
    local sw_before="${vm_before%%|*}"

    echo "===================================================================="
    echo "[CASE] $label (serving=$serving_mode max_tokens=$max_tokens prod_sys=$use_prod_sys env='$env_vars')"

    # Launch ranks 1..3 first, then rank 0:
    for rank in 1 2 3 0; do
        local log_path="/tmp/bench_${label}_r${rank}.log"
        local sys_flag=""
        if [[ "$use_prod_sys" == "0" ]]; then
            sys_flag="TTDD_SYSTEM_PROMPT_OVERRIDE=''"
        fi
        local remote_bin="$BIN"
        local launch_cmd="cd \$HOME/Downloads/TTDD && ( nohup env $env_vars $sys_flag MISTRAL_SERVE_DIAGNOSTIC_GREEDY=1 MISTRAL_SERVE_TRACE_TIMING=1 TTDD_NANO_PROFILE=1 $remote_bin serve --engine mistral --mistral-serving $serving_mode --packages \"\$HOME/Downloads/TTDD/$PKG_NAME\" --rank $rank --port $PORT --host 127.0.0.1 >$log_path 2>&1 </dev/null & )"
        run_on_node "$rank" "$launch_cmd"
    done

    # Wait up to 110 s for HTTP `/v1/models` readiness on rank 0:
    local ready=0
    for _ in $(seq 1 110); do
        if curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
            ready=1
            break
        fi
        sleep 1
    done
    if [[ "$ready" != "1" ]]; then
        echo "[ERROR] Server failed to come ready for $label! Rank 0 log:"
        tail -n 40 "/tmp/bench_${label}_r0.log" || true
        stop_bench_ranks
        return 1
    fi

    local vm_boot
    vm_boot=$(read_vm_metrics)
    local sw_boot="${vm_boot%%|*}"
    local rest_boot="${vm_boot#*|}"
    local dc_boot="${rest_boot%%|*}"
    local wr_boot="${rest_boot#*|}"
    grep -E "\[nano-engine" "/tmp/bench_${label}_r0.log" | tail -n 1 || true

    # Execute cold request (and optional warm second request) via Python SSE timing client:
    python3 - "$PORT" "$max_tokens" "$label" "$OUT_DIR" "$run_warm_second" <<'PY'
import hashlib, json, sys, time, urllib.request

port = int(sys.argv[1])
max_toks = int(sys.argv[2])
label = sys.argv[3]
out_dir = sys.argv[4]
run_warm = sys.argv[5] == "1"

def run_req(tag):
    payload = json.dumps({
        "model": "mistral-5-nano",
        "messages": [{"role": "user", "content": "difference swift vs c++ in detail in 10 chapters"}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_toks,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    pieces = []
    chunk_times = []
    prompt_toks = 0
    comp_toks = 0
    with urllib.request.urlopen(req, timeout=420) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                prompt_toks = obj["usage"].get("prompt_tokens", prompt_toks)
                comp_toks = obj["usage"].get("completion_tokens", comp_toks)
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    pieces.append(txt)
                    chunk_times.append(now)
    t_end = time.perf_counter()
    full_text = "".join(pieces)
    sha16 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16]
    ttft_s = (t_first - t0) if t_first else (t_end - t0)
    dec_window = max(1e-6, t_end - (t_first or t0))
    dec_toks = max(1, (comp_toks - 1) if comp_toks > 1 else max_toks - 1)
    dec_tps = dec_toks / dec_window
    rec = {
        "case": label,
        "phase": tag,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft_s, 4),
        "decode_window_s": round(dec_window, 4),
        "decode_tok_s": round(dec_tps, 3),
        "total_s": round(t_end - t0, 4),
        "sha16": sha16,
        "text": full_text,
    }
    with open(f"{out_dir}/{label}_{tag}.json", "w") as f:
        json.dump(rec, f, indent=2)
    print(f"  [{tag}] prompt={prompt_toks} comp={comp_toks} TTFT={ttft_s:.3f}s decode={dec_tps:.2f} tok/s total={t_end - t0:.3f}s sha={sha16}")

run_req("cold")
if run_warm:
    run_req("warm")
PY

    local vm_after
    vm_after=$(read_vm_metrics)
    local sw_after="${vm_after%%|*}"
    local rest_after="${vm_after#*|}"
    local dc_after="${rest_after%%|*}"
    echo "  WIRED_BOOT(r0..r3)=$wr_boot"
    echo "  SWAPOUTS(r0..r3): before=$sw_before -> boot=$sw_boot -> after=$sw_after"
    echo "  DECOMP(r0..r3):   boot=$dc_boot -> after=$dc_after"
    grep -E "\[mistral-serve-timing\]|\[NANO-PROF" "/tmp/bench_${label}_r0.log" | tail -n 6 || true

    python3 - "$OUT_DIR/${label}_vm.json" "$sw_before" "$sw_boot" "$sw_after" "$dc_boot" "$dc_after" "$wr_boot" "/tmp/bench_${label}_r0.log" <<'PY'
import json, re, sys
out_path, sw_b, sw_boot, sw_a, dc_boot, dc_a, wr_boot, log_path = sys.argv[1:]
log_txt = open(log_path, errors="replace").read()
eng = re.findall(r"\[nano-engine[^\n]+", log_txt)
timings = re.findall(r"\[mistral-serve-timing\][^\n]+", log_txt)
profs = re.findall(r"\[NANO-PROF[^\n]+", log_txt)
with open(out_path, "w") as f:
    json.dump({
        "swap_before": sw_b,
        "swap_boot": sw_boot,
        "swap_after": sw_a,
        "decomp_boot": dc_boot,
        "decomp_after": dc_a,
        "wired_boot": wr_boot,
        "engine_line": eng[-1] if eng else "",
        "serve_timings": timings,
        "nano_prof": profs,
    }, f, indent=2)
PY

    stop_bench_ranks
}

MODE="${1:-all}"

if [[ "$MODE" == "lossless" || "$MODE" == "all" ]]; then
    # 0% Default Lossless Single-Session Cold & Warm Qualification (`K=0` default + `TTDD_NANO_MTP=1` comparison):
    run_cluster_case "loss0_raw_ss" "single-stream" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=16" 256 0 1
    run_cluster_case "loss0_mtp_ss" "single-stream" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=16 TTDD_NANO_MTP=1" 256 0 1
    run_cluster_case "loss0_prod_cont4" "continuous-four" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=16" 256 1 1
fi

if [[ "$MODE" == "ladder" || "$MODE" == "all" ]]; then
    # 1% / 2% / 3% / 4% / 5% Quality-Loss Operating Ladder (vs `loss0_raw_ss` 0% reference):
    for pct in 1 2 3 4 5; do
        run_cluster_case "loss${pct}_raw_ss" "single-stream" "TTDD_NANO_QUALITY_LOSS_PCT=${pct}" 256 0 1
    done
fi

if [[ "$MODE" == "prefill2k" ]]; then
    # Long-Prompt (2,113-token Three-Role Agent Architecture prompt) Cold Super-Prefill + >2K Decode Ladder (0% vs 1%..5%):
    for pct in 0 1 2 3 4 5; do
        run_cluster_case "pref2k_loss${pct}_ss" "single-stream" "TTDD_NANO_QUALITY_LOSS_PCT=${pct}" 128 1 0
    done
    python3 - "$OUT_DIR" <<'PY'
import json, os, sys
out_dir = sys.argv[1]
print("\n==================== 2,113-TOKEN SUPER-PREFILL + >2K DECODE LADDER (0% .. 5%) ====================")
base_ttft = None
for pct in range(0, 6):
    p = os.path.join(out_dir, f"pref2k_loss{pct}_ss_cold.json")
    vp = os.path.join(out_dir, f"pref2k_loss{pct}_ss_vm.json")
    if not os.path.exists(p): continue
    c = json.load(open(p))
    vm = json.load(open(vp)) if os.path.exists(vp) else {}
    ttft = c["ttft_s"]
    if base_ttft is None: base_ttft = ttft
    pf_tps = max(1, c["prompt_tokens"]) / max(1e-3, ttft)
    gain = ((base_ttft / ttft) - 1.0) * 100.0 if base_ttft and ttft > 0 else 0.0
    sw_ok = vm.get("swap_before") == vm.get("swap_after")
    print(f"Tier {pct}% | 2113-Tok TTFT={ttft:.3f}s (Prefill={pf_tps:.2f} tok/s, +{gain:.1f}% faster) | >2K Decode={c['decode_tok_s']:.2f} tok/s | zeroSwap={sw_ok} | sha={c['sha16']}")
PY
    exit 0
fi

if [[ "$MODE" == "kv" || "$MODE" == "all" ]]; then
    # 1) >2K (2,113-token Three-Role Agent Architecture prompt -> DCP Sparse MQA KV Store!) 16-bit vs 8-bit vs 4-bit KV Compression:
    run_cluster_case "kv16_dcp2k_ss" "single-stream" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=16 TTDD_NANO_MTP=0" 128 1 0
    run_cluster_case "kv8_dcp2k_ss"  "single-stream" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=8  TTDD_NANO_MTP=0" 128 1 0
    run_cluster_case "kv4_dcp2k_ss"  "single-stream" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=4  TTDD_NANO_MTP=0" 128 1 0

    # 2) 4-Session (`continuous-four`) Default-Window KV RAM & +L1 Slot Reclamation (`128.0 -> 68.0 -> 36.0 MiB/node` = `-92 MiB/node` / `-368 MiB` cluster + `+108` L1 slots/node!)
    #    PLUS Cold-SSD-KV-Spill Stress (`hot=128` rows/rank = `512` global hot tokens on `2,113`-tok prompt -> `~1,600` cold KV rows spilled to SSD vs `TTDD_NANO_KV_EXPAND_HOT=1` `4x` zero-spill expansion!):
    run_cluster_case "kv16_cont4_default" "continuous-four" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=16" 128 1 0
    run_cluster_case "kv8_cont4_default"  "continuous-four" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=8"  128 1 0
    run_cluster_case "kv4_cont4_default"  "continuous-four" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=4"  128 1 0
    run_cluster_case "kv16_cont4_spill"   "continuous-four" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=16 TTDD_NANO_KV_HOT_ROWS=128 TTDD_NANO_SLOT_KV_HOT=128" 128 1 0
    run_cluster_case "kv8_cont4_save"     "continuous-four" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=8  TTDD_NANO_KV_HOT_ROWS=128 TTDD_NANO_SLOT_KV_HOT=128" 128 1 0
    run_cluster_case "kv4_cont4_save"     "continuous-four" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=4  TTDD_NANO_KV_HOT_ROWS=128 TTDD_NANO_SLOT_KV_HOT=128" 128 1 0
    run_cluster_case "kv4_cont4_expand"   "continuous-four" "TTDD_NANO_QUALITY_LOSS_PCT=0 TTDD_NANO_KV_BITS=4  TTDD_NANO_KV_EXPAND_HOT=1" 128 1 0
fi

# Print consolidated comparison summary with token/character similarity against 0% / 16-bit references:
python3 - "$OUT_DIR" <<'PY'
import difflib, glob, json, os, sys

out_dir = sys.argv[1]

def load_opt(name):
    p = os.path.join(out_dir, name)
    return json.load(open(p)) if os.path.exists(p) else None

print("\n==================== CONSOLIDATED QUALITY LADDER (0% .. 5%) ====================")
ref0 = load_opt("loss0_raw_ss_cold.json")
for pct in range(0, 6):
    c = load_opt(f"loss{pct}_raw_ss_cold.json")
    w = load_opt(f"loss{pct}_raw_ss_warm.json")
    vm = load_opt(f"loss{pct}_raw_ss_vm.json")
    if not c:
        continue
    sim = 100.0
    prefix_chars = len(c["text"])
    if ref0 and pct > 0:
        sim = 100.0 * difflib.SequenceMatcher(None, ref0["text"], c["text"]).ratio()
        common = 0
        for a, b in zip(ref0["text"], c["text"]):
            if a != b:
                break
            common += 1
        prefix_chars = common
    warm_str = f"{w['decode_tok_s']:.2f}" if w else "-"
    sw_ok = (vm["swap_before"] == vm["swap_after"]) if vm else False
    print(f"Tier {pct}% | TTFT={c['ttft_s']:.3f}s | ColdDec={c['decode_tok_s']:.2f} tok/s | WarmDec={warm_str} tok/s | SimVs0%={sim:.1f}% (exactPrefix={prefix_chars} chars) | zeroSwap={sw_ok} ({vm['swap_before'] if vm else '?'}->{vm['swap_after'] if vm else '?'}) | sha={c['sha16']}")

print("\n==================== CONSOLIDATED >2K DCP KV COMPRESSION (16 / 8 / 4-bit) ====================")
ref_kv = load_opt("kv16_dcp2k_ss_cold.json")
for bits in (16, 8, 4):
    c = load_opt(f"kv{bits}_dcp2k_ss_cold.json")
    vm = load_opt(f"kv{bits}_dcp2k_ss_vm.json")
    if not c:
        continue
    sim = 100.0
    common = len(c["text"])
    if ref_kv and bits != 16:
        sim = 100.0 * difflib.SequenceMatcher(None, ref_kv["text"], c["text"]).ratio()
        common = 0
        for a, b in zip(ref_kv["text"], c["text"]):
            if a != b:
                break
            common += 1
    row_b = {16: 1024, 8: 544, 4: 288}[bits]
    sw_ok = (vm["swap_before"] == vm["swap_after"]) if vm else False
    eng = vm.get("engine_line", "") if vm else ""
    print(f"KV {bits:2d}-bit ({row_b:4d} B/row) | TTFT={c['ttft_s']:.3f}s | >2K Decode={c['decode_tok_s']:.2f} tok/s | SimVs16b={sim:.1f}% (exactPrefix={common} chars) | zeroSwap={sw_ok} | {eng}")

ref_c4 = load_opt("kv16_cont4_default_cold.json") or load_opt("kv16_cont4_spill_cold.json")
if ref_c4:
    print("\n==================== 4-SESSION (continuous-four) KV RAM SAVING & COLD-SPILL ELIMINATION ====================")
    for tag in (
        "kv16_cont4_default", "kv8_cont4_default", "kv4_cont4_default",
        "kv16_cont4_spill", "kv8_cont4_save", "kv4_cont4_save", "kv4_cont4_expand",
    ):
        c = load_opt(f"{tag}_cold.json")
        vm = load_opt(f"{tag}_vm.json")
        if not c:
            continue
        base = load_opt("kv16_cont4_default_cold.json") if "default" in tag else load_opt("kv16_cont4_spill_cold.json")
        sim = 100.0 * difflib.SequenceMatcher(None, (base or ref_c4)["text"], c["text"]).ratio()
        sw_ok = (vm["swap_before"] == vm["swap_after"]) if vm else False
        eng = vm.get("engine_line", "") if vm else ""
        print(f"{tag:18s} | TTFT={c['ttft_s']:.3f}s | >2K Decode={c['decode_tok_s']:.2f} tok/s | SimVs16b={sim:.1f}% | zeroSwap={sw_ok} | {eng}")
PY
