#!/usr/bin/env python3
"""Node-only verification for Nano shared-KV (4x1M indexer memory qualification).

Boots the candidate `mistral-run/ttdd-opt` on port 8090 with
`TTDD_NANO_SHARED_KV=1 TTDD_NANO_INDEXER_PREALLOC=1` (preallocating q8 indexer stores to
`ceil(1,048,576 / 4)` rows per slot/block), sends a short deterministic request, checks
the `[nano-shared-kv]` telemetry, and reports per-rank `Swapouts` deltas.

Preconditions mirror `verify_nano_lockstep.py`: production serve processes must be stopped
first, and this tool never modifies production `mistral-run/ttdd`, `bin/ttdd`, or `ttdd-test`.
Run from the MacBook; commands execute over SSH on the four nodes only.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import verify_nano_lockstep as v  # noqa: E402



def parse_shared_kv(lines: str, rank: int) -> dict[str, str]:
    pattern = re.compile(r"\[nano-shared-kv rank=(\d+)\s+([^\]]+)\]")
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=v.DEFAULT_PORT)
    parser.add_argument("--l1-slots", type=int, default=2048)
    parser.add_argument("--tier", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--skip-preflight", action="store_true")
    args = parser.parse_args()

    if not args.skip_preflight:
        v.preflight()
    env = {
        "TTDD_NANO_SHARED_KV": "1",
        "TTDD_NANO_INDEXER_PREALLOC": "1",
        "TTDD_NANO_SHARED_KV_L1_SLOTS": str(args.l1_slots),
        "TTDD_NANO_QUALITY_LOSS_PCT": str(args.tier),
        "TTDD_NANO_KV_BITS": "8",
    }
    tag = "sharedkv"
    try:
        info = v.boot_cluster(tag, "continuous-four", args.port, env)
        logs = v.fetch_logs(tag)
        telemetry = {rank: parse_shared_kv(logs[rank], rank) for rank in range(4)}
        for rank in range(4):
            t = telemetry[rank]
            print(f"rank{rank} shared-kv telemetry: {t}", flush=True)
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
        if any(sw_boot[r] != sw_before[r] for r in range(4)):
            raise AssertionError(f"boot swapout delta nonzero: {sw_before} -> {sw_boot}")
        if any(sw_after[r] != sw_boot[r] for r in range(4)):
            raise AssertionError(
                f"runtime swapouts occurred during shared-KV request: {sw_boot} -> {sw_after}")
        print("SHARED-KV VERIFY PASS", flush=True)
        return 0
    finally:
        v.stop_candidate_cluster()


if __name__ == "__main__":
    raise SystemExit(main())
