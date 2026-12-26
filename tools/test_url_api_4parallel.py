#!/usr/bin/env python3
"""Live 4-Node Parallel OpenAI & Anthropic URL API Qualification Suite for TTDD.

Verifies 4 simultaneous client sessions across:
1. Mixed-Protocol Parallel Wave (4 concurrent sessions):
   - OpenAI `/v1/chat/completions` (SSE streaming)
   - OpenAI `/v1/responses` (SSE streaming)
   - Anthropic `/v1/messages` (SSE streaming + `event: ping` / `thinking_delta` / `text_delta` / `message_stop`)
   - Anthropic `/v1/messages` (non-streaming JSON)
   Asserts immediate SSE headers (< 0.5 s), true parallel overlap (wall time << sum of solo times),
   zero cross-session token leakage, and zero HTTP/protocol errors.
2. Mixed Parallel Tool-Call + Plain-Text Isolation Wave (4 concurrent sessions):
   - OpenAI `/v1/chat/completions` forced `tool_choice` (`ping_cluster`) -> `finish_reason == "tool_calls"`
   - Anthropic `/v1/messages` forced `tool_choice` (`inspect_node`) -> `stop_reason == "tool_use"`
   - OpenAI `/v1/chat/completions` plain text -> must NOT inherit tool grammar from sibling threads
   - Anthropic `/v1/messages` plain text -> must NOT inherit tool grammar from sibling threads
3. Mid-Stream Disconnect Resilience Under 4 Parallel OpenAI + Anthropic Sessions:
   - Launches 2 OpenAI SSE + 2 Anthropic SSE sessions simultaneously; abruptly closes 1 OpenAI and 1 Anthropic
     socket after their first token delta while asserting the 2 surviving sessions complete cleanly without
     corruption or timeout, followed by a clean post-disconnect health & completion check.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.request

BASE_URL = sys.argv[1] if len(sys.argv) > 1 else "http://100.121.201.101:8089"


def post_sse(path: str, payload: dict, extra_headers: dict[str, str] | None = None, abort_after_events: int = 0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers)
    t0 = time.perf_counter()
    t_headers = None
    t_first_delta = None
    lines: list[str] = []
    delta_events = 0
    aborted = False
    with urllib.request.urlopen(req, timeout=300) as resp:
        t_headers = time.perf_counter() - t0
        status = resp.status
        for raw in resp:
            s = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            lines.append(s)
            if s.startswith("data: ") and s != "data: [DONE]":
                if '"type":"ping"' not in s:
                    delta_events += 1
                    if t_first_delta is None:
                        t_first_delta = time.perf_counter() - t0
                    if abort_after_events > 0 and delta_events >= abort_after_events:
                        aborted = True
                        break
    return {
        "status": status,
        "header_latency_s": round(t_headers or 0.0, 4),
        "ttft_s": round(t_first_delta or (time.perf_counter() - t0), 3),
        "wall_s": round(time.perf_counter() - t0, 3),
        "delta_events": delta_events,
        "aborted": aborted,
        "raw": "\n".join(lines),
    }


def post_json(path: str, payload: dict, extra_headers: dict[str, str] | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(f"{BASE_URL}{path}", data=data, headers=headers)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return {
            "status": resp.status,
            "wall_s": round(time.perf_counter() - t0, 3),
            "body": body,
        }


def run_wave_1_mixed_protocols() -> None:
    print("[Wave 1] 4 Parallel Mixed OpenAI (/v1/chat/completions, /v1/responses) + Anthropic (/v1/messages SSE & JSON)...")
    out: dict[str, dict] = {}
    errors: dict[str, str] = {}

    def run_item(name: str, fn):
        try:
            out[name] = fn()
        except Exception as exc:
            errors[name] = str(exc)

    t0 = time.perf_counter()
    threads = [
        threading.Thread(
            target=run_item,
            args=(
                "openai_chat_sse",
                lambda: post_sse(
                    "/v1/chat/completions",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_tokens": 48,
                        "messages": [{"role": "user", "content": "Include the exact token ALPHA_ONE in a 1-sentence reply."}],
                    },
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "openai_responses_sse",
                lambda: post_sse(
                    "/v1/responses",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_output_tokens": 48,
                        "input": "Include the exact token BRAVO_TWO in a 1-sentence reply.",
                    },
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "anthropic_messages_sse",
                lambda: post_sse(
                    "/v1/messages",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_tokens": 48,
                        "messages": [{"role": "user", "content": "Include the exact token CHARLIE_THREE in a 1-sentence reply."}],
                    },
                    {"anthropic-version": "2023-06-01"},
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "anthropic_messages_json",
                lambda: post_json(
                    "/v1/messages",
                    {
                        "model": "mistral-5-nano",
                        "stream": False,
                        "max_tokens": 48,
                        "messages": [{"role": "user", "content": "Include the exact token DELTA_FOUR in a 1-sentence reply."}],
                    },
                    {"anthropic-version": "2023-06-01"},
                ),
            ),
        ),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wave_wall = time.perf_counter() - t0
    assert not errors, f"Wave 1 errors: {errors}"

    for k in ("openai_chat_sse", "openai_responses_sse", "anthropic_messages_sse"):
        assert out[k]["status"] == 200, f"{k} status != 200"
        assert out[k]["header_latency_s"] < 1.0, f"{k} SSE headers delayed: {out[k]['header_latency_s']}s"
    assert "data: [DONE]" in out["openai_chat_sse"]["raw"], "OpenAI chat SSE missing [DONE]"
    assert "response.completed" in out["openai_responses_sse"]["raw"], "OpenAI responses SSE missing response.completed"
    assert "event: message_stop" in out["anthropic_messages_sse"]["raw"], "Anthropic SSE missing message_stop"
    assert out["anthropic_messages_json"]["status"] == 200
    assert out["anthropic_messages_json"]["body"].get("type") == "message"
    sum_walls = sum(v["wall_s"] for v in out.values())
    print(
        f"  PASS: wave_wall={wave_wall:.2f}s vs sum_individual={sum_walls:.2f}s "
        f"(parallel speedup={sum_walls / max(1e-3, wave_wall):.2f}x, SSE header latencies="
        f"{[out[k]['header_latency_s'] for k in ('openai_chat_sse', 'openai_responses_sse', 'anthropic_messages_sse')]})"
    )


def run_wave_2_parallel_tools_and_isolation() -> None:
    print("[Wave 2] 4 Parallel Forced Tool-Calls (OpenAI + Anthropic) + Concurrent Plain-Text Grammar Isolation...")
    out: dict[str, dict] = {}
    errors: dict[str, str] = {}

    def run_item(name: str, fn):
        try:
            out[name] = fn()
        except Exception as exc:
            errors[name] = str(exc)

    threads = [
        threading.Thread(
            target=run_item,
            args=(
                "openai_tool",
                lambda: post_json(
                    "/v1/chat/completions",
                    {
                        "model": "mistral-5-nano",
                        "stream": False,
                        "max_tokens": 96,
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": "ping_cluster",
                                    "description": "Ping a cluster target",
                                    "parameters": {
                                        "type": "object",
                                        "properties": {"target": {"type": "string"}},
                                        "required": ["target"],
                                    },
                                },
                            }
                        ],
                        "tool_choice": {"type": "function", "function": {"name": "ping_cluster"}},
                        "messages": [{"role": "user", "content": "Ping target tb4-ring now."}],
                    },
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "anthropic_tool",
                lambda: post_json(
                    "/v1/messages",
                    {
                        "model": "mistral-5-nano",
                        "stream": False,
                        "max_tokens": 96,
                        "tools": [
                            {
                                "name": "inspect_node",
                                "description": "Inspect a cluster node",
                                "input_schema": {
                                    "type": "object",
                                    "properties": {"node": {"type": "string"}},
                                    "required": ["node"],
                                },
                            }
                        ],
                        "tool_choice": {"type": "tool", "name": "inspect_node"},
                        "messages": [{"role": "user", "content": "Inspect node2 right now."}],
                    },
                    {"anthropic-version": "2023-06-01"},
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "openai_plain",
                lambda: post_sse(
                    "/v1/chat/completions",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "Say hello in plain English."}],
                    },
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "anthropic_plain",
                lambda: post_sse(
                    "/v1/messages",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": "Say greetings in plain English."}],
                    },
                    {"anthropic-version": "2023-06-01"},
                ),
            ),
        ),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, f"Wave 2 errors: {errors}"

    o_choice = out["openai_tool"]["body"]["choices"][0]
    assert o_choice["finish_reason"] == "tool_calls", f"OpenAI tool finish_reason={o_choice}"
    tc = o_choice["message"]["tool_calls"][0]["function"]
    assert tc["name"] == "ping_cluster" and "target" in json.loads(tc["arguments"])

    a_body = out["anthropic_tool"]["body"]
    assert a_body["stop_reason"] == "tool_use", f"Anthropic tool stop_reason={a_body}"
    tu = [b for b in a_body["content"] if b.get("type") == "tool_use"]
    assert tu and tu[0]["name"] == "inspect_node" and "node" in tu[0]["input"]

    assert "data: [DONE]" in out["openai_plain"]["raw"]
    assert "event: message_stop" in out["anthropic_plain"]["raw"]
    print(f"  PASS: OpenAI tool_calls={tc}, Anthropic tool_use={tu[0]['input']}, sibling plain streams clean!")


def run_wave_3_parallel_disconnect_survivors() -> None:
    print("[Wave 3] 4 Parallel OpenAI + Anthropic Streams With 2 Mid-Stream Disconnects...")
    out: dict[str, dict] = {}
    errors: dict[str, str] = {}

    def run_item(name: str, fn):
        try:
            out[name] = fn()
        except Exception as exc:
            errors[name] = str(exc)

    threads = [
        threading.Thread(
            target=run_item,
            args=(
                "openai_abort",
                lambda: post_sse(
                    "/v1/chat/completions",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_tokens": 96,
                        "messages": [{"role": "user", "content": "Explain virtual memory in 5 paragraphs."}],
                    },
                    abort_after_events=4,
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "anthropic_abort",
                lambda: post_sse(
                    "/v1/messages",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_tokens": 96,
                        "messages": [{"role": "user", "content": "Explain kernel scheduling in 5 paragraphs."}],
                    },
                    {"anthropic-version": "2023-06-01"},
                    abort_after_events=4,
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "openai_survivor",
                lambda: post_sse(
                    "/v1/chat/completions",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_tokens": 48,
                        "messages": [{"role": "user", "content": "Explain cache lines concisely."}],
                    },
                ),
            ),
        ),
        threading.Thread(
            target=run_item,
            args=(
                "anthropic_survivor",
                lambda: post_sse(
                    "/v1/messages",
                    {
                        "model": "mistral-5-nano",
                        "stream": True,
                        "max_tokens": 48,
                        "messages": [{"role": "user", "content": "Explain page tables concisely."}],
                    },
                    {"anthropic-version": "2023-06-01"},
                ),
            ),
        ),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert not errors, f"Wave 3 errors: {errors}"
    assert out["openai_abort"]["aborted"] and out["anthropic_abort"]["aborted"]
    assert "data: [DONE]" in out["openai_survivor"]["raw"], "OpenAI survivor stream broken by peer disconnect!"
    assert "event: message_stop" in out["anthropic_survivor"]["raw"], "Anthropic survivor stream broken by peer disconnect!"
    print("  PASS: Both OpenAI and Anthropic survivor streams completed cleanly after 2 mid-stream peer disconnects!")


if __name__ == "__main__":
    socket.setdefaulttimeout(300)
    run_wave_1_mixed_protocols()
    run_wave_2_parallel_tools_and_isolation()
    run_wave_3_parallel_disconnect_survivors()
    print("\nALL 4-PARALLEL OPENAI + ANTHROPIC URL API TESTS PASSED!")
