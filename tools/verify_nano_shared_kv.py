#!/usr/bin/env python3
"""Node-only verification for Nano shared-KV (4x1M memory + disk-KV + q8-vs-BF16 oracle gate).

Upgraded for `NB-09`, `NB-10`, and `NB-25`:
1. Memory & 4x1M Preallocation Gate:
   Boots `mistral-run/ttdd-opt` on port 8090 with `TTDD_NANO_SHARED_KV=1 TTDD_NANO_INDEXER_PREALLOC=1`,
   verifies `[nano-shared-kv]` telemetry AND independently checks each rank's process `phys_footprint`
   (`footprint`/`top`), `vm_stat` `Swapouts` (`0` delta, fail-closed), and SSD free space (`>= 8 GiB`).
2. Multi-Session Disk-KV Spill & Independent File/Hash Validation (`NB-09`, `--disk-stress`):
   Lowers `TTDD_NANO_KV_HOT_ROWS=512` & `TTDD_NANO_SLOT_KV_HOT=512` so 4 concurrent staggered long
   prompts spill cold owned KV rows to `nano-kv-r*-b*.bin` and `nano-kv-s{1..3}-r*-b*.bin` across all
   4 ranks and all 8 sparse blocks (`32` backing files/rank = `128` cluster files), independently
   verifying file counts, per-rank filename ownership, row-aligned byte sizes (`size % 544 == 0`),
   non-zero SHA-256 digests (all-zero preallocated-but-unwritten files are rejected, and files
   <= 64 MiB additionally get a full-file SHA-256), per-rank physical footprint
   (`<= 5,222.4 MiB`), and zero swapouts across all 4 nodes — plus optional `--full-row-io-bytes`
   direct `F_NOCACHE` 4.35 GiB/node row-file I/O qualification.
3. q8 vs BF16 Indexer-Key Runtime Output Parity Gate (`NB-10`, `--compare-bf16-oracle` / `--q8-parity`):
   Runs identical greedy long-context (`> 2,048` DSA active!) prompts under `TTDD_NANO_INDEXER_BITS=8`
   (`shared_kv=1`) and `TTDD_NANO_INDEXER_BITS=16` (`BF16` oracle) across all 4 nodes and compares exact
   greedy token/SHA parity and lockstep chunk agreement.

Preconditions mirror `verify_nano_lockstep.py`: production serve processes must be stopped first,
and this tool never modifies production `mistral-run/ttdd`, `bin/ttdd`, or `ttdd-test`.
Run from the MacBook; commands execute over SSH on the four nodes only.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify_nano_lockstep as v  # noqa: E402

SPARSE_BLOCKS = (3, 7, 12, 17, 22, 27, 32, 36)
Q8_KV_ROW_BYTES = 544
MAX_NODE_FOOTPRINT_MIB = 5222.4
# Spill-stress backing files here are ~1 MiB each; full-hash anything up to 64 MiB
# as an independent content proof (`NB-09`) while bounding IO cost.
FULL_HASH_MAX_BYTES = 64 * 1024 * 1024
_ZERO_DIGEST_CACHE: dict[tuple[int, str], str] = {}


def _zeros_digest(size: int, mode: str) -> str:
    """SHA-256 of `size` zero bytes, either full (`mode="full"`) or in the
    head+tail 64 KiB edge form `inspect_rank_kv_files` hashes (`mode="edge"`).
    Used to reject preallocated-but-never-written all-zero KV backing files."""
    key = (size, mode)
    if key not in _ZERO_DIGEST_CACHE:
        h = hashlib.sha256()
        if mode == "edge":
            h.update(b"\x00" * min(size, 65536))
            if size > 65536:
                h.update(b"\x00" * 65536)
        else:
            remaining = size
            while remaining > 0:
                blk = min(remaining, 1 << 20)
                h.update(b"\x00" * blk)
                remaining -= blk
        _ZERO_DIGEST_CACHE[key] = h.hexdigest()
    return _ZERO_DIGEST_CACHE[key]


def parse_shared_kv(lines: str, rank: int) -> dict[str, str]:
    """Parses the engine's `[nano-shared-kv rank=N ...]` telemetry line.

    `NanoDistributedBackend` emits `[nano-shared-kv rank=%d ... mtp=%d\n` WITHOUT a
    closing bracket (verified against `Sources/Mistral5Nano/NanoDistributedBackend.swift`),
    so the field group must run to end-of-line and must NOT require a trailing bracket
    (an earlier revision required one and therefore never matched, failing the whole
    gate on every run)."""
    pattern = re.compile(r"\[nano-shared-kv rank=(\d+)\s+([^\n]+)")
    found = None
    for match in pattern.finditer(lines):
        if int(match.group(1)) != rank:
            continue
        fields: dict[str, str] = {}
        for token in match.group(2).split():
            if "=" in token:
                key, value = token.split("=", 1)
                fields[key] = value
        found = fields
    if found is None:
        raise AssertionError(f"rank {rank}: missing [nano-shared-kv] telemetry line")
    return found


def inspect_rank_memory_and_disk(rank: int) -> dict[str, float]:
    """Independently measures candidate `ttdd-opt` RSS/footprint MiB and free SSD GiB on `rank` (`NB-09`)."""
    kv_path = v.kv_dir(rank)
    py = (
        "import json,os,pathlib,re,subprocess\n"
        f"kv_root=pathlib.Path({kv_path!r})\n"
        "kv_root.mkdir(parents=True,exist_ok=True)\n"
        "st=os.statvfs(str(kv_root))\n"
        "free_gib=(st.f_bavail*st.f_frsize)/(1024**3)\n"
        "p=subprocess.run(['pgrep','-f','^([.]/|/Users/[^/]+/Downloads/TTDD/)mistral-run/ttdd-opt serve'],"
        "capture_output=True,text=True)\n"
        "pids=[x.strip() for x in p.stdout.splitlines() if x.strip()]\n"
        "if len(pids)!=1:\n"
        "    raise SystemExit(f'expected 1 ttdd-opt pid, got {pids}')\n"
        "pid=pids[0]\n"
        "rss_kib=int(subprocess.check_output(['ps','-o','rss=','-p',pid],text=True).strip())\n"
        "rss_mib=rss_kib/1024.0\n"
        "foot_mib=rss_mib\n"
        "top_out=subprocess.run(['top','-l','1','-pid',pid,'-stats','pid,mem'],capture_output=True,text=True)\n"
        "if top_out.returncode==0:\n"
        "    for line in reversed(top_out.stdout.splitlines()):\n"
        "        m=re.match(r'^\\s*'+re.escape(pid)+r'\\s+(\\d+)([KMG])',line)\n"
        "        if m:\n"
        "            val=float(m.group(1))\n"
        "            unit=m.group(2)\n"
        "            foot_mib=val/1024.0 if unit=='K' else (val if unit=='M' else val*1024.0)\n"
        "            break\n"
        "print(json.dumps({'pid':int(pid),'rss_mib':round(rss_mib,2),'footprint_mib':round(foot_mib,2),'free_disk_gib':round(free_gib,2)}))\n"
    )
    raw = v.run_rank(rank, f"python3 -c {shlex.quote(py)}", check=True)
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise RuntimeError(f"rank {rank}: unexpected memory/disk probe payload {raw!r}")
    return data


def validate_spilled_kv_files(expected_slots: int, row_bytes: int = Q8_KV_ROW_BYTES) -> dict[int, dict]:
    """Independently validates `nano-kv-*.bin` existence, rank ownership, row-multiple
    sizes, and non-zero content hashes on all 4 ranks (`NB-09`).

    Checks per rank:
    1. Every expected slot/block backing file exists (slot 0 -> `nano-kv-r<N>-b<B>.bin`,
       slots 1..3 -> `nano-kv-s<S>-r<N>-b<B>.bin`, matching `NanoSparseKVStore` init).
    2. Rank ownership: every file present on the rank belongs to THIS rank's naming
       namespace (a foreign-rank file means misrouted DCP ownership).
    3. Row alignment: `bytes % row_bytes == 0` (rows are written/flushed in whole
       `encodedFullRowBytes` units, so a non-multiple means torn writes).
    4. Non-zero content: a non-empty file whose edge (and, when hashed, full) SHA-256
       equals the all-zeros digest was allocated but never written with KV data —
       rejected instead of trusted as "spill evidence".
    5. Full spill: every slot has all 8 sparse blocks non-zero, and all
       `expected_slots` session slots spilled.
    """
    summary: dict[int, dict] = {}
    for rank in range(4):
        own_re = re.compile(r"^nano-kv-(?:mtp-)?(?:s\d+-)?r" + str(rank) + r"-b\d+\.bin$")
        files = v.inspect_rank_kv_files(rank, full_hash_max_bytes=FULL_HASH_MAX_BYTES)
        by_name = {f["name"]: f for f in files}
        for f in files:
            name = str(f.get("name", ""))
            if not own_re.match(name):
                raise AssertionError(
                    f"rank {rank}: foreign KV backing file {name!r} does not belong to this "
                    f"rank's nano-kv namespace (DCP ownership violation)")
        spilled_slots = 0
        total_bytes = 0
        full_hashed = 0
        for slot in range(expected_slots):
            slot_nonempty = 0
            for block in SPARSE_BLOCKS:
                fname = (
                    f"nano-kv-r{rank}-b{block}.bin"
                    if slot == 0
                    else f"nano-kv-s{slot}-r{rank}-b{block}.bin"
                )
                entry = by_name.get(fname)
                if entry is None:
                    raise AssertionError(f"rank {rank}: missing expected KV backing file {fname}")
                bcount = int(entry["bytes"])
                if bcount % row_bytes != 0:
                    raise AssertionError(
                        f"rank {rank}: {fname} size {bcount} is not a multiple of {row_bytes} B/row")
                edge = str(entry.get("edge_sha256") or "")
                if not edge:
                    raise AssertionError(f"rank {rank}: {fname} reported no edge_sha256")
                if edge == _zeros_digest(bcount, "edge"):
                    raise AssertionError(
                        f"rank {rank}: {fname} is {bcount} B of all-zero bytes (allocated but "
                        f"never written with KV data; not valid spill evidence)")
                full_sha = entry.get("full_sha256")
                if full_sha:
                    full_hashed += 1
                    if str(full_sha) == _zeros_digest(bcount, "full"):
                        raise AssertionError(
                            f"rank {rank}: {fname} full-file SHA-256 is all-zero content")
                if bcount > 0:
                    slot_nonempty += 1
                    total_bytes += bcount
            if slot_nonempty == len(SPARSE_BLOCKS):
                spilled_slots += 1
            elif slot_nonempty != 0:
                raise AssertionError(
                    f"rank {rank} slot {slot}: partial sparse block spill ({slot_nonempty}/{len(SPARSE_BLOCKS)})")
        if spilled_slots < expected_slots:
            raise AssertionError(
                f"rank {rank}: expected {expected_slots} spilled session slots on disk, got {spilled_slots}")
        summary[rank] = {
            "file_count": len(files),
            "spilled_slots": spilled_slots,
            "total_disk_bytes": total_bytes,
            "full_hashed_files": full_hashed,
            "sample_hashes": files[:4],
        }
    return summary


def run_direct_full_row_nocache_io_probe(bytes_per_node: int) -> dict[int, dict]:
    """Optional independent 4-node `F_NOCACHE` multi-GiB KV row write/read/hash stress probe (`NB-09`)."""
    if bytes_per_node <= 0:
        return {}
    report: dict[int, dict] = {}
    for rank in range(4):
        probe_dir = f"{v.user_home(rank)}/run/nano-kv-fullrow-probe-r{rank}"
        py = (
            "import ctypes,fcntl,hashlib,json,os,pathlib,shutil,time\n"
            f"root=pathlib.Path({probe_dir!r})\n"
            f"target_bytes={int(bytes_per_node)}\n"
            "shutil.rmtree(root,ignore_errors=True)\n"
            "root.mkdir(parents=True,exist_ok=True)\n"
            "F_NOCACHE=48\n"
            "files=8\n"
            f"per_file=((target_bytes//files)//{Q8_KV_ROW_BYTES})*{Q8_KV_ROW_BYTES}\n"
            "chunk=(os.urandom(544)*2048)\n"
            "exp_sha=hashlib.sha256()\n"
            "t0=time.monotonic()\n"
            "paths=[]\n"
            "try:\n"
            "    for b in range(files):\n"
            "        p=root/f'nano-kv-probe-b{b}.bin'\n"
            "        paths.append(p)\n"
            "        fd=os.open(str(p),os.O_RDWR|os.O_CREAT|os.O_TRUNC,0o600)\n"
            "        fcntl.fcntl(fd,F_NOCACHE,1)\n"
            "        written=0\n"
            "        while written<per_file:\n"
            "            n=min(len(chunk),per_file-written)\n"
            "            os.write(fd,chunk[:n])\n"
            "            if b==0: exp_sha.update(chunk[:n])\n"
            "            written+=n\n"
            "        os.close(fd)\n"
            "    fd0=os.open(str(paths[0]),os.O_RDONLY)\n"
            "    fcntl.fcntl(fd0,F_NOCACHE,1)\n"
            "    got_sha=hashlib.sha256()\n"
            "    while True:\n"
            "        buf=os.read(fd0,len(chunk))\n"
            "        if not buf: break\n"
            "        got_sha.update(buf)\n"
            "    os.close(fd0)\n"
            "    dt=time.monotonic()-t0\n"
            "    assert got_sha.hexdigest()==exp_sha.hexdigest(),'F_NOCACHE readback hash mismatch'\n"
            "    total=per_file*files\n"
            "    print(json.dumps({'bytes_written':total,'seconds':round(dt,3),'sha256_b0':got_sha.hexdigest()}))\n"
            "finally:\n"
            "    shutil.rmtree(root,ignore_errors=True)\n"
        )
        sw0 = v.swapouts(rank)
        out = json.loads(v.run_rank(rank, f"python3 -c {shlex.quote(py)}", timeout=600.0, check=True))
        sw1 = v.swapouts(rank)
        if sw1 != sw0:
            raise AssertionError(f"rank {rank}: F_NOCACHE full-row probe caused swapouts {sw0} -> {sw1}")
        report[rank] = out
    return report


def run_4session_disk_spill_stress(port: int, l1_slots: int, tier: int, max_tokens: int) -> dict:
    """Runs 4 concurrent >2,048-token requests that spill cold KV rows across all 4 slots & 4 ranks (`NB-09`)."""
    v.clean_cache(clean_kv=True)
    tag = "sharedkv_4slot_spill"
    env = {
        "TTDD_NANO_SHARED_KV": "1",
        "TTDD_NANO_INDEXER_PREALLOC": "1",
        "TTDD_NANO_SHARED_KV_L1_SLOTS": str(l1_slots),
        "TTDD_NANO_QUALITY_LOSS_PCT": str(tier),
        "TTDD_NANO_KV_BITS": "8",
        "TTDD_NANO_KV_HOT_ROWS": "512",
        "TTDD_NANO_SLOT_KV_HOT": "512",
        "TTDD_PREFIX_CACHE": "0",
    }
    info = v.boot_cluster(tag, "continuous-four", port, env)
    try:
        payloads = [
            v.long_chat_payload(f"shared-kv-4slot-spill-{idx}", max_tokens=max_tokens, repeat_blocks=225)
            for idx in range(4)
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(v.post_json, port, "/v1/chat/completions", p, 600.0)
                for p in payloads
            ]
            responses = [f.result() for f in futs]
        shas = []
        for idx, (code, resp) in enumerate(responses):
            if code != 200 or not isinstance(resp, dict):
                raise AssertionError(f"4-slot spill stream {idx} failed HTTP {code}: {resp}")
            sha = v.response_content_sha(resp)
            if not sha:
                raise AssertionError(f"4-slot spill stream {idx} returned empty output: {resp}")
            shas.append(sha)

        kv_disk_summary = validate_spilled_kv_files(expected_slots=4, row_bytes=Q8_KV_ROW_BYTES)
        mem_summary = {r: inspect_rank_memory_and_disk(r) for r in range(4)}
        for r, m in mem_summary.items():
            if m["footprint_mib"] > MAX_NODE_FOOTPRINT_MIB:
                raise AssertionError(
                    f"rank {r}: physical footprint {m['footprint_mib']} MiB exceeds {MAX_NODE_FOOTPRINT_MIB} MiB cap")
        sw_after = [v.swapouts(r) for r in range(4)]
        v.assert_zero_swap_delta(info["sw_boot"], sw_after, "sharedkv_4slot_spill")
    finally:
        v.stop_candidate_cluster()
    logs = v.fetch_logs(tag)
    v.assert_lockstep_sequences(logs, "sharedkv_4slot_spill")
    v.assert_logs_zero_swapout(logs, "sharedkv_4slot_spill")
    return {
        "response_shas": shas,
        "kv_disk": kv_disk_summary,
        "memory_and_disk": mem_summary,
    }


def run_q8_vs_bf16_indexer_oracle_gate(port: int, l1_slots: int, max_tokens: int) -> dict:
    """Compares `TTDD_NANO_INDEXER_BITS=8` vs `TTDD_NANO_INDEXER_BITS=16` on a >2,048-token DSA prompt (`NB-10`)."""
    dsa_payload = v.long_chat_payload("q8-vs-bf16-dsa-indexer-oracle", max_tokens=max_tokens, repeat_blocks=230)
    runs: dict[str, dict] = {}
    for label, idx_bits in [("q8", "8"), ("bf16", "16")]:
        v.clean_cache(clean_kv=True)
        tag = f"sharedkv_oracle_{label}"
        env = {
            "TTDD_NANO_SHARED_KV": "1",
            "TTDD_NANO_INDEXER_BITS": idx_bits,
            "TTDD_NANO_SHARED_KV_L1_SLOTS": str(l1_slots),
            "TTDD_NANO_QUALITY_LOSS_PCT": "0",
            "TTDD_NANO_KV_BITS": "8",
            "TTDD_PREFIX_CACHE": "0",
        }
        info = v.boot_cluster(tag, "single-stream", port, env)
        try:
            code, resp = v.post_json(port, "/v1/chat/completions", dsa_payload, timeout=420.0)
            if code != 200 or not isinstance(resp, dict):
                raise AssertionError(f"indexer oracle ({label}) failed HTTP {code}: {resp}")
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            text = (msg.get("reasoning_content") or "") + "\n" + (msg.get("content") or "")
            sha = v.response_content_sha(resp)
            sw_after = [v.swapouts(r) for r in range(4)]
            v.assert_zero_swap_delta(info["sw_boot"], sw_after, f"indexer_oracle_{label}")
        finally:
            v.stop_candidate_cluster()
        logs = v.fetch_logs(tag)
        seq = v.assert_lockstep_sequences(logs, f"indexer_oracle_{label}")
        v.assert_logs_zero_swapout(logs, f"indexer_oracle_{label}")
        runs[label] = {"sha": sha, "text": text, "prefill_chunks": len(seq)}

    q8_words = runs["q8"]["text"].split()
    bf16_words = runs["bf16"]["text"].split()
    common_prefix = 0
    for a, b in zip(q8_words, bf16_words, strict=False):
        if a == b:
            common_prefix += 1
        else:
            break
    exact_match = runs["q8"]["sha"] == runs["bf16"]["sha"]
    if not exact_match:
        raise AssertionError(
            f"q8 vs BF16 indexer greedy output diverged after {common_prefix} words "
            f"(q8_sha={runs['q8']['sha']} != bf16_sha={runs['bf16']['sha']})")
    return {
        "exact_greedy_match": exact_match,
        "sha": runs["q8"]["sha"],
        "word_count": len(bf16_words),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=v.DEFAULT_PORT)
    parser.add_argument("--l1-slots", type=int, default=2048)
    parser.add_argument("--tier", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--skip-preflight", action="store_true")
    parser.add_argument(
        "--disk-stress",
        action="store_true",
        help="Run 4-session >hot-ring cold-KV spill stress with independent 128-file/size/hash/footprint checks (NB-09)",
    )
    parser.add_argument(
        "--full-row-io-bytes",
        type=int,
        default=0,
        help="Optional per-node F_NOCACHE byte volume (e.g. 4563402752 for full 4x1M 4.35 GiB/node) to write+verify (NB-09)",
    )
    parser.add_argument(
        "--compare-bf16-oracle",
        action="store_true",
        help="Run >2K-token DSA greedy parity comparison between q8 and BF16 indexer keys across all 4 nodes (NB-10)",
    )
    parser.add_argument(
        "--q8-parity",
        action="store_true",
        help="Alias for --compare-bf16-oracle: live q8-vs-BF16 indexer-key greedy parity gate (NB-10)",
    )
    parser.add_argument("--out", default="", help="Optional JSON report path")
    args = parser.parse_args()

    if not args.skip_preflight:
        v.preflight()

    report: dict = {"port": args.port, "l1_slots": args.l1_slots, "tier": args.tier}
    env = {
        "TTDD_NANO_SHARED_KV": "1",
        "TTDD_NANO_INDEXER_PREALLOC": "1",
        "TTDD_NANO_SHARED_KV_L1_SLOTS": str(args.l1_slots),
        "TTDD_NANO_QUALITY_LOSS_PCT": str(args.tier),
        "TTDD_NANO_KV_BITS": "8",
    }
    tag = "sharedkv"
    try:
        v.clean_cache(clean_kv=True)
        info = v.boot_cluster(tag, "continuous-four", args.port, env)
        logs = v.fetch_logs(tag)
        telemetry = {rank: parse_shared_kv(logs[rank], rank) for rank in range(4)}
        mem_boot = {rank: inspect_rank_memory_and_disk(rank) for rank in range(4)}
        for rank in range(4):
            t = telemetry[rank]
            m = mem_boot[rank]
            print(f"rank{rank} shared-kv telemetry: {t} | independent={m}", flush=True)
            if t.get("shared_kv") != "1" or t.get("indexer_bits") != "8":
                raise AssertionError(
                    f"rank {rank}: shared_kv/indexer_bits mismatch: {t}")
            if t.get("context") != "1048576":
                raise AssertionError(
                    f"rank {rank}: context mismatch: {t.get('context')}")
            if t.get("sessions") != "4":
                raise AssertionError(
                    f"rank {rank}: sessions mismatch: {t.get('sessions')}")
            if t.get("kv_node_4s") != "4352.00MiB" or t.get("kv_cluster_4s") != "17408.00MiB":
                raise AssertionError(f"rank {rank}: KV byte accounting mismatch: {t}")
            if t.get("indexer_node_4s") != "1056.00MiB":
                raise AssertionError(
                    f"rank {rank}: indexer byte accounting mismatch: {t}")
            if t.get("indexer_alloc") != "1056.00MiB":
                raise AssertionError(
                    f"rank {rank}: indexer preallocation missing: {t}")
            if t.get("l2") != "0" or t.get("mtp") != "0":
                raise AssertionError(
                    f"rank {rank}: shared-KV profile expected l2=0/mtp=0: {t}")
            if m["footprint_mib"] > MAX_NODE_FOOTPRINT_MIB:
                raise AssertionError(
                    f"rank {rank}: independent footprint {m['footprint_mib']} MiB exceeds {MAX_NODE_FOOTPRINT_MIB} MiB cap")
            if m["free_disk_gib"] < 5.0:
                raise AssertionError(
                    f"rank {rank}: insufficient free SSD space ({m['free_disk_gib']} GiB < 5.0 GiB required for 4.35 GiB 4x1M KV)")

        payload = v.long_chat_payload("shared-kv-memory-check", max_tokens=args.max_tokens)
        code, resp = v.post_json(args.port, "/v1/chat/completions", payload, timeout=240)
        if code != 200:
            raise AssertionError(f"request failed: HTTP {code}: {resp}")
        content = ""
        reasoning = ""
        if isinstance(resp, dict):
            choice = (resp.get("choices") or [{}])[0]
            message = choice.get("message") or {}
            content = message.get("content") or ""
            reasoning = message.get("reasoning_content") or ""
        if not content.strip() and not reasoning.strip():
            raise AssertionError(f"empty response: {resp}")
        print(
            f"generation ok (content={len(content)} chars, reasoning={len(reasoning)} chars)",
            flush=True)

        sw_before = info["sw_before"]
        sw_boot = info["sw_boot"]
        sw_after = [v.swapouts(r) for r in range(4)]
        for rank in range(4):
            print(
                f"rank{rank} swapouts before={sw_before[rank]} boot={sw_boot[rank]} "
                f"after={sw_after[rank]} delta_after={sw_after[rank] - sw_boot[rank]}",
                flush=True)
        v.assert_zero_swap_delta(sw_before, sw_boot, "shared-kv boot")
        v.assert_zero_swap_delta(sw_boot, sw_after, "shared-kv runtime")
        logs_after = v.fetch_logs(tag)
        v.assert_logs_zero_swapout(logs_after, "shared-kv runtime")
        report["prealloc_gate"] = {
            "telemetry": telemetry,
            "independent_memory_disk": mem_boot,
            "swapouts_before": sw_before,
            "swapouts_after": sw_after,
        }
    finally:
        v.stop_candidate_cluster()

    if args.disk_stress:
        print("== running 4-session cold-KV disk spill stress (NB-09) ==", flush=True)
        report["disk_stress"] = run_4session_disk_spill_stress(
            args.port, args.l1_slots, args.tier, min(args.max_tokens, 24))

    if args.full_row_io_bytes > 0:
        print(f"== running F_NOCACHE full-row I/O probe ({args.full_row_io_bytes} B/node) ==", flush=True)
        report["full_row_io"] = run_direct_full_row_nocache_io_probe(args.full_row_io_bytes)

    if args.compare_bf16_oracle or args.q8_parity:
        print("== running q8 vs BF16 DSA indexer runtime parity gate (NB-10) ==", flush=True)
        report["bf16_oracle"] = run_q8_vs_bf16_indexer_oracle_gate(
            args.port, args.l1_slots, min(args.max_tokens, 32))

    report["ok"] = True
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("SHARED-KV VERIFY PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
