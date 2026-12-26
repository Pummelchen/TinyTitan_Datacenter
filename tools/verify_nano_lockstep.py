#!/usr/bin/env python3
"""Node-only verification for Nano LLM cache/lockstep changes.

Modes:
  fault-injection  asymmetric node-local cache corruption/missing/quota divergence in
                   continuous-four and single-stream; exact greedy replay + lockstep logs.
  image-lockstep   image prompt on slot 0 with MTP enabled (continuous-four), lockstep
                   prefill sequences on all four ranks, parity with single-stream.
  mtp-continuity   solo slot-0 MTP -> concurrent D>=2 batch -> solo resumed; asserts
                   mtpVerifySteps keeps advancing and desync counter is zero.
  all              run all three suites.

The tool only launches the candidate `mistral-run/ttdd-opt` on port 8090, never touches
`mistral-run/ttdd` or `ttdd-test`, and stops the candidate cluster on exit.
Run from the MacBook; commands execute over SSH on the four nodes only.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import re
import shlex
import struct
import subprocess
import sys
import time
import urllib.parse
import zlib
from pathlib import Path

USERS = ["node1", "node2", "node3", "node4"]
NODES = [None, "node2@10.44.12.2", "node3@10.44.23.2", "node4@10.44.41.2"]
CANDIDATE_BIN = "./mistral-run/ttdd-opt"
DEFAULT_PORT = 8090
DEFAULT_CACHE_DIR_NAME = "ttdd-cache-verify"


def run_rank(rank: int, cmd: str, timeout: float = 60.0, check: bool = True,
             input_text: str | None = None) -> str:
    if rank == 0:
        shell_cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "node1", cmd]
    else:
        wrapped = f"ssh -o BatchMode=yes -o ConnectTimeout=6 {NODES[rank]} {shlex.quote(cmd)}"
        shell_cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "node1", wrapped]
    proc = subprocess.run(
        shell_cmd, capture_output=True, text=True, timeout=timeout, input=input_text)
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"rank {rank} command failed ({proc.returncode}): {cmd}\n{proc.stderr.strip()}")
    return proc.stdout.strip()


def user_home(rank: int) -> str:
    return f"/Users/{USERS[rank]}/Downloads/TTDD"


def preflight() -> None:
    print("== preflight ==", flush=True)
    for rank in range(4):
        user = USERS[rank]
        host = run_rank(rank, "hostname")
        route = run_rank(rank, "route -n get default | awk '/interface:/{print $2}'")
        console = run_rank(rank, "stat -f %Su /dev/console")
        bpf = run_rank(rank, "[ -r /dev/bpf0 ] && [ -w /dev/bpf0 ] && echo ok || echo deny")
        prod = run_rank(
            rank,
            "pgrep -f '(/Users/.*/Downloads/TTDD/)?(bin|mistral-run)/ttdd(-test)? serve' | wc -l | tr -d ' '",
            check=False)
        candidate = run_rank(
            rank, "pgrep -f 'mistral-run/ttdd-opt serve' | wc -l | tr -d ' '", check=False)
        print(
            f"   rank{rank} {user}@{host} console={console} route={route} "
            f"bpf={bpf} prod_serve={prod} candidate={candidate}",
            flush=True)
        if route != "en1":
            raise RuntimeError(f"rank {rank} default route is not en1")
        if bpf != "ok":
            raise RuntimeError(f"rank {rank} lacks BPF access")
        if prod not in ("", "0"):
            raise RuntimeError(
                f"rank {rank} has an existing production serve process; refusing to interfere")
        if candidate not in ("", "0"):
            run_rank(rank, "pkill -TERM -f 'mistral-run/ttdd-opt serve' || true", check=False)
    time.sleep(1.0)


def stop_candidate_cluster() -> None:
    for rank in range(4):
        run_rank(rank, "pkill -TERM -f 'mistral-run/ttdd-opt serve' 2>/dev/null || true",
                 check=False)
    time.sleep(2.0)
    for rank in range(4):
        run_rank(rank, "pkill -KILL -f 'mistral-run/ttdd-opt serve' 2>/dev/null || true",
                 check=False)
    time.sleep(1.0)


def swapouts(rank: int) -> int:
    out = run_rank(
        rank,
        "python3 -c \"import re,subprocess; s=subprocess.check_output(['vm_stat'],text=True); "
        "print(re.search(r'Swapouts:\\s*(\\d+)',s).group(1))\"",
        check=False)
    try:
        return int(out)
    except ValueError:
        return -1


def cache_dir(rank: int, cache_name: str) -> str:
    return f"{user_home(rank)}/run/{cache_name}"


def clean_cache() -> None:
    for rank in range(4):
        d = cache_dir(rank, DEFAULT_CACHE_DIR_NAME)
        run_rank(rank, f"rm -rf {shlex.quote(d)} && mkdir -p {shlex.quote(d)}")


def boot_cluster(tag: str, serving: str, port: int, env: dict[str, str],
                 per_rank_env: dict[int, dict[str, str]] | None = None) -> dict:
    stop_candidate_cluster()
    sw_before = [swapouts(r) for r in range(4)]
    print(f"== boot tag={tag} serving={serving} port={port} ==", flush=True)
    for rank in [1, 2, 3, 0]:
        user = USERS[rank]
        env_map = dict(env)
        env_map.setdefault("TTDD_CACHE_DIR", cache_dir(rank, DEFAULT_CACHE_DIR_NAME))
        env_map.setdefault(
            "TTDD_CACHE_METRICS_PATH",
            f"{user_home(rank)}/run/ttdd-cache-verify.metrics.json")
        env_map.setdefault("MISTRAL_SERVE_TRACE_LOCKSTEP", "1")
        env_map.setdefault("MISTRAL_SERVE_TRACE_TIMING", "1")
        env_map.setdefault("MISTRAL_SERVE_DIAGNOSTIC_GREEDY", "1")
        env_map.setdefault("TTDD_RESPONSE_CACHE", "0")
        # Keep the verification prompts short enough for repeated candidate boots; the
        # cache/lockstep code paths only require a handful of pinned/block milestones.
        env_map.setdefault("TTDD_SYSTEM_PROMPT_OVERRIDE",
                           "You are a concise deterministic test assistant.")
        if per_rank_env and rank in per_rank_env:
            env_map.update(per_rank_env[rank])
        log_path = log_path_for(tag, rank)
        env_assign = " ".join(
            f"{k}={shlex.quote(v)}" for k, v in sorted(env_map.items()))
        cmd = (
            f"cd {shlex.quote(user_home(rank))} && "
            f"( nohup env {env_assign} {CANDIDATE_BIN} serve --engine mistral "
            f"--mistral-serving {serving} --rank {rank} "
            f"--packages {shlex.quote(user_home(rank) + '/models/mistral5nano-fast')} "
            f"--port {port} --timeout 600 >{shlex.quote(log_path)} 2>&1 </dev/null & )")
        run_rank(rank, cmd)
    deadline = time.monotonic() + 180.0
    healthy = False
    while time.monotonic() < deadline:
        code = run_rank(
            0,
            f"curl -s -o /dev/null -w '%{{http_code}}' --max-time 3 "
            f"http://100.121.201.101:{port}/v1/models || true",
            check=False, timeout=10)
        if code == "200":
            healthy = True
            break
        time.sleep(1.5)
    if not healthy:
        tail = run_rank(0, f"tail -n 40 {shlex.quote(log_path_for(tag, 0))}", check=False)
        raise RuntimeError(f"cluster did not become healthy for tag {tag}:\n{tail}")
    sw_boot = [swapouts(r) for r in range(4)]
    return {"tag": tag, "sw_before": sw_before, "sw_boot": sw_boot}


def log_path_for(tag: str, rank: int) -> str:
    return f"/tmp/ttdd_nano_verify_{tag}_r{rank}.log"


def post_json(port: int, path: str, payload: dict, timeout: float = 300.0) -> tuple[int, dict | str]:
    body = json.dumps(payload)
    cmd = (
        f"curl -s --max-time {int(timeout)} -w '\\n%{{http_code}}' "
        f"-X POST http://100.121.201.101:{port}{path} "
        f"-H 'Content-Type: application/json' --data-binary @-")
    proc = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "node1", cmd],
        capture_output=True, text=True, timeout=timeout + 20, input=body)
    if proc.returncode != 0:
        return 0, proc.stderr.strip()
    text = proc.stdout
    if "\n" not in text:
        return 0, text
    raw, status = text.rsplit("\n", 1)
    try:
        status_code = int(status.strip())
    except ValueError:
        status_code = 0
    try:
        return status_code, json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return status_code, raw


def response_content_sha(response: dict) -> str:
    try:
        choice = response["choices"][0]
        message = choice.get("message") or {}
        content = choice.get("text") or message.get("content") or ""
        reasoning = message.get("reasoning_content") or ""
        return hashlib.sha256((reasoning + "\x1f" + content).encode()).hexdigest()
    except Exception:
        return ""


def fetch_logs(tag: str) -> dict[int, str]:
    logs = {}
    for rank in range(4):
        logs[rank] = run_rank(
            rank, f"cat {shlex.quote(log_path_for(tag, rank))} 2>/dev/null || true",
            check=False)
    return logs


def parse_lockstep_prefill(log: str) -> list[tuple[int, int]]:
    out = []
    pattern = re.compile(
        r"MISTRAL_LOCKSTEP[^\n]*rank=(\d+)[^\n]*action=prefill[^\n]*"
        r"cursor=(\d+) n=(\d+)")
    for match in pattern.finditer(log):
        out.append((int(match.group(2)), int(match.group(3))))
    return out


def parse_restores(log: str) -> list[dict]:
    out = []
    pattern = re.compile(
        r"MISTRAL_LOCKSTEP[^\n]*rank=(\d+)[^\n]*action=restore[^\n]*"
        r"proposed=(-?\d+) all=(\d+) restored=(\d+)")
    for match in pattern.finditer(log):
        out.append({
            "rank": int(match.group(1)),
            "proposed": int(match.group(2)),
            "all": int(match.group(3)),
            "restored": int(match.group(4)),
        })
    return out


def assert_lockstep_sequences(logs: dict[int, str], label: str) -> list[tuple[int, int]]:
    seqs = {rank: parse_lockstep_prefill(logs[rank]) for rank in range(4)}
    for rank in range(4):
        if not seqs[rank]:
            raise AssertionError(f"{label}: no lockstep prefill lines for rank {rank}")
    reference = seqs[0]
    for rank in range(1, 4):
        if seqs[rank] != reference:
            raise AssertionError(
                f"{label}: rank{rank} prefill sequence differs from rank0: "
                f"{seqs[rank][:8]} vs {reference[:8]}")
    return reference


def assert_restores_agree(logs: dict[int, str], label: str) -> list[dict]:
    per_rank = {}
    for rank in range(4):
        entries = parse_restores(logs[rank])
        if rank == 0:
            # Both rank0 scheduler and worker logs can exist on node1 only for workers? rank0
            # has role=rank0 restore entries; workers have role=worker.
            rank0_entries = [e for e in entries if e["rank"] == 0]
        else:
            rank0_entries = entries
        if not rank0_entries:
            raise AssertionError(f"{label}: no restore lockstep line for rank {rank}")
        per_rank[rank] = rank0_entries
    max_len = max(len(v) for v in per_rank.values())
    for index in range(max_len):
        vals = []
        for rank in range(4):
            if index < len(per_rank[rank]):
                vals.append(per_rank[rank][index]["restored"])
        if len(set(vals)) > 1:
            raise AssertionError(f"{label}: restore values diverge across ranks: {vals}")
    return [per_rank[r][0] for r in range(4)]


def make_test_png(width: int = 64, height: int = 64) -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF))
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        for x in range(width):
            raw.extend(((x * 4) & 255, (y * 4) & 255, 128))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
        + chunk(b"IEND", b""))
    return base64.b64encode(png).decode("ascii")


def long_chat_payload(seed: str, max_tokens: int = 6) -> dict:
    system = (
        "You are a precise coding assistant. " + seed + ". "
        + "Keep answers short and deterministic.")
    filler = " ".join(
        ["alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"] * 24)
    return {
        "model": "mistral-5-nano",
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": "Summarize this passage: " + filler + " " + seed},
        ],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }


def run_fault_suite(port: int) -> dict:
    results: dict = {"baseline": {}}
    payload = long_chat_payload("fault injection prefix one", max_tokens=6)
    for serving in ["continuous-four", "single-stream"]:
        tag_base = f"fault_{serving}_base"
        clean_cache()
        boot_cluster(tag_base, serving, port, {
            "TTDD_NANO_QUALITY_LOSS_PCT": "0",
            "TTDD_NANO_PREFIX_MILESTONES": "128,256",
        })
        try:
            code, resp = post_json(port, "/v1/chat/completions", payload, timeout=240)
            if code != 200 or not isinstance(resp, dict):
                raise AssertionError(f"fault baseline {serving} failed HTTP {code}: {resp}")
            base_sha = response_content_sha(resp)
        finally:
            stop_candidate_cluster()
        logs_base = fetch_logs(tag_base)
        base_seq = assert_lockstep_sequences(logs_base, f"fault {serving} baseline")
        results["baseline"][serving] = {
            "sha": base_sha, "prefill_chunks": len(base_seq)}

        # Asymmetric faults: rank1 missing blobs (phantom rows), rank2 corrupted blob,
        # rank3 wiped cache + tiny quota on reboot, rank0 intact.
        run_rank(1, f"find {shlex.quote(cache_dir(1, DEFAULT_CACHE_DIR_NAME) + '/blobs')} "
                    "-name '*.bin' -delete 2>/dev/null || true")
        run_rank(2, f"python3 - <<'PY'\n"
                    f"import pathlib\n"
                    f"root=pathlib.Path('{cache_dir(2, DEFAULT_CACHE_DIR_NAME)}/blobs')\n"
                    f"for p in sorted(root.glob('*.bin'))[:2]:\n"
                    f"    d=bytearray(p.read_bytes())\n"
                    f"    if len(d)>4096: d[4096]^=0xFF\n"
                    f"    else: d[0]^=0xFF\n"
                    f"    p.write_bytes(d)\n"
                    f"PY")
        run_rank(3, f"rm -rf {shlex.quote(cache_dir(3, DEFAULT_CACHE_DIR_NAME))} && "
                    f"mkdir -p {shlex.quote(cache_dir(3, DEFAULT_CACHE_DIR_NAME))}")

        tag_fault = f"fault_{serving}_corrupt"
        boot_cluster(
            tag_fault, serving, port, {
                "TTDD_NANO_QUALITY_LOSS_PCT": "0",
                "TTDD_NANO_PREFIX_MILESTONES": "128,256",
            },
            per_rank_env={3: {"TTDD_CACHE_QUOTA_BYTES": "1024"}})
        try:
            # Replay the same prompt twice so a second request exercises post-fallback caches.
            for attempt in range(2):
                code, resp = post_json(port, "/v1/chat/completions", payload, timeout=240)
                if code != 200 or not isinstance(resp, dict):
                    raise AssertionError(
                        f"fault {serving} attempt {attempt} failed HTTP {code}: {resp}")
                sha = response_content_sha(resp)
                if sha != base_sha:
                    raise AssertionError(
                        f"fault {serving} attempt {attempt}: content hash mismatch "
                        f"{sha} != {base_sha}")
            sw_after = [swapouts(r) for r in range(4)]
        finally:
            stop_candidate_cluster()
        logs = fetch_logs(tag_fault)
        seq = assert_lockstep_sequences(logs, f"fault {serving} corrupted")
        restores = assert_restores_agree(logs, f"fault {serving} corrupted")
        results[serving] = {
            "prefill_chunks": len(seq),
            "restores": restores,
            "swapouts": sw_after,
        }
    results["ok"] = True
    return results


def run_image_suite(port: int) -> dict:
    png = make_test_png()
    payload = {
        "model": "mistral-5-nano",
        "messages": [
            {"role": "system", "content": "You describe images concisely."},
            {"role": "user", "content": [
                {"type": "text", "text": "Describe the main color in one short sentence."},
                {"type": "image_url", "image_url": {
                    "url": f"data:image/png;base64,{png}"}},
            ]},
        ],
        "max_tokens": 8,
        "temperature": 0,
        "stream": False,
    }
    env = {
        "TTDD_NANO_QUALITY_LOSS_PCT": "1",
        "TTDD_NANO_MTP": "1",
        "TTDD_NANO_PREFIX_MILESTONES": "128,256",
    }
    results = {}
    cases = [
        ("continuous-four", "continuous-four", {}),
        ("continuous-four-n1", "continuous-four",
         {"TTDD_NANO_TEST_PREFILL_CHUNK_TOKENS": "1"}),
        ("single-stream", "single-stream", {}),
    ]
    for label, serving, extra_env in cases:
        tag = f"image_{label}"
        run_env = dict(env)
        run_env.update(extra_env)
        boot_cluster(tag, serving, port, run_env)
        try:
            code, resp = post_json(port, "/v1/chat/completions", payload, timeout=240)
            if code != 200 or not isinstance(resp, dict):
                raise AssertionError(f"image {label} failed HTTP {code}: {resp}")
            sha = response_content_sha(resp)
        finally:
            stop_candidate_cluster()
        logs = fetch_logs(tag)
        seq = assert_lockstep_sequences(logs, f"image {label}")
        media_lines = [
            line for line in logs[0].splitlines()
            if "MISTRAL_LOCKSTEP" in line and "action=prefill" in line and "media=1" in line
        ]
        if not media_lines:
            raise AssertionError(f"image {label}: no media=1 lockstep prefill line on rank0")
        if label == "continuous-four-n1":
            if any(n != 1 for _, n in seq):
                raise AssertionError(
                    f"image forced N==1 failed: chunk sizes were {[n for _, n in seq][:12]}")
            if len(media_lines) != len(seq):
                raise AssertionError(
                    f"image forced N==1 media line count {len(media_lines)} != chunks {len(seq)}")
        swap_values = [int(x) for x in re.findall(r"swapOut=(\d+)", logs[0])]
        if any(v != 0 for v in swap_values):
            raise AssertionError(f"image {label}: non-zero swapOut in rank0 log: {swap_values}")
        results[label] = {
            "sha": sha, "prefill_chunks": len(seq),
            "media_chunks": len(media_lines),
            "swap_out_max": max(swap_values) if swap_values else 0,
        }
    reference = results["continuous-four"]["sha"]
    for label in ("continuous-four-n1", "single-stream"):
        if results[label]["sha"] != reference:
            raise AssertionError(
                f"image lockstep parity mismatch: {label} vs continuous-four greedy output differs")
    results["ok"] = True
    return results


def run_mtp_suite(port: int) -> dict:
    tag = "mtp_continuity"
    payload_a = {
        "model": "mistral-5-nano",
        "messages": [{"role": "user",
                      "content": "Write a detailed numbered list about compilers."}],
        "max_tokens": 180,
        "temperature": 0,
        "stream": False,
    }
    payload_b = {
        "model": "mistral-5-nano",
        "messages": [{"role": "user",
                      "content": "Name three sorting algorithms briefly."}],
        "max_tokens": 18,
        "temperature": 0,
        "stream": False,
    }
    boot_cluster(tag, "continuous-four", port, {
        "TTDD_NANO_QUALITY_LOSS_PCT": "1",
        "TTDD_NANO_MTP": "1",
        "TTDD_NANO_MTP_K": "2",
    })
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fut_a = pool.submit(post_json, port, "/v1/chat/completions", payload_a, 300.0)
            time.sleep(3.0)
            fut_b = pool.submit(post_json, port, "/v1/chat/completions", payload_b, 300.0)
            code_b, resp_b = fut_b.result()
            code_a, resp_a = fut_a.result()
        if code_b != 200 or not isinstance(resp_b, dict):
            raise AssertionError(f"MTP short request failed HTTP {code_b}: {resp_b}")
        if code_a != 200 or not isinstance(resp_a, dict):
            raise AssertionError(f"MTP long request failed HTTP {code_a}: {resp_a}")
    finally:
        stop_candidate_cluster()
    logs = fetch_logs(tag)
    traces = []
    pattern = re.compile(
        r"MISTRAL_MTP_TRACE rank=0 slot=(\d+) mtpSteps=(\d+) mtpAcc=(\d+) "
        r"mtpProp=(\d+) desync=(\d+) activeVocab=(\d+) generated=(\d+)")
    for match in pattern.finditer(logs[0]):
        traces.append({
            "slot": int(match.group(1)),
            "steps": int(match.group(2)),
            "accepted": int(match.group(3)),
            "proposed": int(match.group(4)),
            "desync": int(match.group(5)),
            "activeVocab": int(match.group(6)),
            "generated": int(match.group(7)),
        })
    slot0 = [t for t in traces if t["slot"] == 0]
    slot1 = [t for t in traces if t["slot"] == 1]
    if not slot0 or not slot1:
        raise AssertionError(f"MTP continuity: missing slot traces: {traces}")
    if slot0[-1]["steps"] <= slot1[-1]["steps"]:
        raise AssertionError(
            f"MTP continuity: slot0 steps did not continue after concurrent batch: {traces}")
    if any(t["desync"] != 0 for t in traces):
        raise AssertionError(f"MTP continuity: non-zero desync fallback: {traces}")
    if slot0[-1]["proposed"] <= 0:
        raise AssertionError(f"MTP continuity: no draft proposals: {traces}")
    return {"ok": True, "traces": traces, "log0": logs[0][-2000:]}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["fault-injection", "image-lockstep", "mtp-continuity", "all"])
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    results: dict = {"mode": args.mode, "port": args.port}
    try:
        preflight()
        if args.mode in ("fault-injection", "all"):
            results["fault"] = run_fault_suite(args.port)
        if args.mode in ("image-lockstep", "all"):
            results["image"] = run_image_suite(args.port)
        if args.mode in ("mtp-continuity", "all"):
            results["mtp"] = run_mtp_suite(args.port)
        results["ok"] = True
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(json.dumps(results, indent=2), flush=True)
        return 0
    except Exception as exc:
        results["ok"] = False
        results["error"] = str(exc)
        if args.out:
            Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"VERIFY FAILED: {exc}", file=sys.stderr, flush=True)
        return 1
    finally:
        stop_candidate_cluster()


if __name__ == "__main__":
    sys.exit(main())
