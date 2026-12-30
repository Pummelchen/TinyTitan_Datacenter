#!/usr/bin/env python3
"""Local OpenAI-compatible context-fitting shim for ShinkaEvolve + Unsloth Studio.

Shinka sends the whole multi-file genome for every proposal, which exceeds the
local model's 256K-token context. This proxy transparently fits each request by
showing a rotating subset of complete genome files that fits the token budget,
keeping all non-code instructions intact. It forwards to the upstream local
llama-server/Unsloth Studio endpoint (default http://127.0.0.1:8888/v1).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

TASK_DIR = Path(__file__).resolve().parent
LOG_PATH = TASK_DIR / "logs" / "context_proxy.log"
MAX_CONTEXT_TOKENS = int(os.environ.get("SHINKA_CONTEXT_MAX_TOKENS", "256000"))
MAX_OUTPUT_RESERVE = 4096
CODE_BLOCK_RE = re.compile(r"(```[A-Za-z0-9_+.-]*\n)(.*?)(```)", re.DOTALL)
FILE_HEADER_RE = re.compile(r"^=== FILE: (.+?) ===\s*$", re.MULTILINE)

_token_cache: Dict[str, int] = {}
_token_lock = threading.Lock()
_select_counter = 0
_select_lock = threading.Lock()


def load_dotenv() -> None:
    env_file = TASK_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


class ProxyState:
    def __init__(self) -> None:
        load_dotenv()
        self.upstream = (os.environ.get("LOCAL_LLM_UPSTREAM_URL") or "http://127.0.0.1:8888/v1").rstrip("/")
        self.api_key = os.environ.get("LOCAL_LLM_API_KEY") or os.environ.get("LOCAL_OPENAI_API_KEY") or ""
        self.model_id = os.environ.get("LOCAL_LLM_MODEL_ID") or "dendriteholdings/Ingot-VIII-35B"
        self.max_context = int(os.environ.get("SHINKA_CONTEXT_MAX_TOKENS", str(MAX_CONTEXT_TOKENS)))
        self.max_output_reserve = int(os.environ.get("SHINKA_CONTEXT_OUTPUT_RESERVE", str(MAX_OUTPUT_RESERVE)))
        self.session = requests.Session()
        self.upstream_lock = threading.Lock()

    def auth_headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        use_cache = len(text) <= 600_000
        key = hashlib.sha256(text.encode("utf-8")).hexdigest() if use_cache else None
        if key:
            with _token_lock:
                if key in _token_cache:
                    return _token_cache[key]
        try:
            r = self.session.post(
                self.upstream + "/tokenize",
                headers=self.auth_headers(),
                json={"content": text},
                timeout=120,
            )
            r.raise_for_status()
            n = len(r.json().get("tokens", []))
        except Exception:
            # Conservative fallback (~3.2 chars/token for Swift/C code)
            n = int(len(text) / 3.2) + 1
        if key:
            with _token_lock:
                _token_cache[key] = n
        return n

    def extract_files(self, block: str) -> List[Tuple[str, str]]:
        matches = list(FILE_HEADER_RE.finditer(block))
        if not matches:
            return []
        files: List[Tuple[str, str]] = []
        for i, m in enumerate(matches):
            path = m.group(1).strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(block)
            body = block[start:end]
            # Trim a trailing EVOLVE-BLOCK-END marker from the last file body.
            body = re.sub(r"\n?//\s*EVOLVE-BLOCK-END\s*\n?\s*$", "\n", body)
            if not body.endswith("\n"):
                body += "\n"
            files.append((path, body))
        return files

    def _next_offset(self) -> int:
        global _select_counter
        with _select_lock:
            val = _select_counter
            _select_counter += 1
        return val

    def compress_genome_block(self, block: str, budget_tokens: int, offset_seed: int) -> Tuple[str, str]:
        files = self.extract_files(block)
        if not files:
            # Unknown code layout: truncate by conservative char budget.
            max_chars = max(500, int(budget_tokens * 3.2))
            if len(block) <= max_chars:
                return block, "raw"
            cut = block[:max_chars]
            cut = cut.rsplit("\n", 1)[0]
            return cut + "\n// [truncated by 256K context shim]\n", "truncated-raw"

        file_tokens = []
        for path, body in files:
            file_tokens.append((path, body, self.count_tokens(body)))
        total_tokens = sum(t for _, _, t in file_tokens)
        overhead = 128
        if total_tokens + overhead <= budget_tokens:
            return block, f"all {len(files)}/{len(files)} files"

        n = len(file_tokens)
        idx = offset_seed % n
        remaining = budget_tokens - overhead
        selected: List[Tuple[str, str]] = []
        skipped_oversize = 0
        for _ in range(n):
            path, body, tok = file_tokens[idx % n]
            idx += 1
            if tok + 8 <= remaining:
                selected.append((path, body))
                remaining -= tok + 8
            elif not selected and remaining > 1024:
                # Include a line-aligned prefix of the first file if it alone exceeds the budget.
                approx_chars = max(1024, int(remaining * 3.15))
                head = body[:approx_chars]
                head = head.rsplit("\n", 1)[0] + "\n// [truncated by 256K context shim]\n"
                selected.append((path, head))
                remaining = 0
            else:
                skipped_oversize += 1
            if remaining < 512:
                break

        if not selected:
            # Fallback: include the smallest file.
            path, body, tok = min(file_tokens, key=lambda x: x[2])
            head = body[: max(1024, int(budget_tokens * 3.15))]
            selected = [(path, head)]

        chosen_paths = [p for p, _ in selected]
        parts = [
            "// EVOLVE-BLOCK-START\n",
            f"// [context-shim] showing {len(selected)}/{n} complete engine files (rotating subset) to fit "
            f"{self.max_context} token context; only edit listed files; do not delete unlisted files.\n",
        ]
        for path, body in selected:
            parts.append(f"=== FILE: {path} ===\n")
            parts.append(body if body.endswith("\n") else body + "\n")
        parts.append("// EVOLVE-BLOCK-END\n")
        return "".join(parts), f"subset {len(selected)}/{n} files ({','.join(chosen_paths[:4])}{'...' if len(chosen_paths) > 4 else ''})"

    def compress_messages(self, messages: List[Dict[str, Any]], max_prompt_tokens: int) -> Tuple[List[Dict[str, Any]], int, str]:
        """Fit messages under max_prompt_tokens. Returns (messages, tokens, summary)."""
        # Count non-genome overhead and collect genome blocks across messages.
        genome_blocks = []
        for mi, msg in enumerate(messages):
            content = msg.get("content", "")
            if not isinstance(content, str):
                continue
            for match in CODE_BLOCK_RE.finditer(content):
                if "=== FILE:" in match.group(2):
                    genome_blocks.append((mi, match))

        def build(per_block_budget: int) -> Tuple[List[Dict[str, Any]], int, str]:
            new_messages = [dict(m) for m in messages]
            summaries: List[str] = []
            block_counter = 0
            for mi, msg in enumerate(new_messages):
                content = msg.get("content", "")
                if not isinstance(content, str) or "=== FILE:" not in content:
                    continue

                def repl(m: re.Match) -> str:
                    nonlocal block_counter
                    body = m.group(2)
                    if "=== FILE:" not in body:
                        return m.group(0)
                    offset = self._next_offset() + block_counter
                    block_counter += 1
                    compressed, summ = self.compress_genome_block(body, per_block_budget, offset)
                    summaries.append(summ)
                    return m.group(1) + compressed + m.group(3)

                new_messages[mi]["content"] = CODE_BLOCK_RE.sub(repl, content)
            total_text = "\n".join(str(m.get("content") or "") for m in new_messages)
            # Add a small chat-template safety margin.
            tokens = self.count_tokens(total_text) + 256
            return new_messages, tokens, "; ".join(summaries)

        if not genome_blocks:
            total_text = "\n".join(str(m.get("content") or "") for m in messages)
            tokens = self.count_tokens(total_text) + 256
            if tokens <= max_prompt_tokens:
                return messages, tokens, "passthrough"
            # Truncate oversized non-genome content conservatively.
            max_chars = max(2000, int(max_prompt_tokens * 3.0))
            new_messages = [dict(m) for m in messages]
            remaining = max_chars
            for mi in range(len(new_messages) - 1, -1, -1):
                c = new_messages[mi].get("content")
                if not isinstance(c, str):
                    continue
                keep = max(1000, min(len(c), remaining))
                if keep < len(c):
                    new_messages[mi]["content"] = c[:keep] + "\n// [truncated by 256K context shim]\n"
                remaining = max(0, remaining - keep)
            total_text = "\n".join(str(m.get("content") or "") for m in new_messages)
            tokens = self.count_tokens(total_text) + 256
            return new_messages, tokens, "truncated-generic"

        num_blocks = len(genome_blocks)
        # Reserve ~2500 tokens for system/prompt text around genome blocks.
        per_block = max(4000, (max_prompt_tokens - 2500) // max(1, num_blocks))
        best_msgs = messages
        best_tokens = 10**9
        best_summary = "uncompressed"
        for attempt in range(5):
            new_msgs, tokens, summary = build(per_block)
            best_msgs, best_tokens, best_summary = new_msgs, tokens, summary
            if tokens <= max_prompt_tokens:
                return new_msgs, tokens, summary
            overshoot = tokens / max(1, max_prompt_tokens)
            per_block = int(per_block / max(1.15, overshoot * 1.05))
            if per_block < 2000:
                break
        # Last-resort trim of message contents.
        new_msgs = [dict(m) for m in best_msgs]
        max_chars = max(2000, int(max_prompt_tokens * 3.0))
        remaining_chars = max_chars
        for mi in range(len(new_msgs) - 1, -1, -1):
            c = new_msgs[mi].get("content")
            if not isinstance(c, str):
                continue
            keep = max(1000, min(len(c), remaining_chars))
            if keep < len(c):
                new_msgs[mi]["content"] = c[:keep] + "\n// [truncated by 256K context shim]\n"
            remaining_chars = max(0, remaining_chars - keep)
        total_text = "\n".join(str(m.get("content") or "") for m in new_msgs)
        tokens = self.count_tokens(total_text) + 256
        return new_msgs, tokens, best_summary + "; final-trim"


STATE: Optional[ProxyState] = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    def _send_json(self, code: int, obj: Any) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_raw(self, code: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        assert STATE is not None
        if self.path.rstrip("/") in ("/health", "/v1/health"):
            self._send_json(200, {
                "status": "ok",
                "upstream": STATE.upstream,
                "max_context_tokens": STATE.max_context,
                "model": STATE.model_id,
            })
            return
        if self.path.rstrip("/").endswith("/models") or self.path.rstrip("/") == "/models":
            try:
                r = STATE.session.get(STATE.upstream + "/models", headers=STATE.auth_headers(), timeout=10)
                self._send_raw(r.status_code, r.content)
            except Exception as e:
                self._send_json(502, {"error": str(e)})
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:
        assert STATE is not None
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        path = self.path.rstrip("/")
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"invalid JSON: {e}"})
            return

        # Pass through embeddings unchanged (endpoint already serves bge-small sidecar).
        if path.endswith("/embeddings"):
            try:
                r = STATE.session.post(STATE.upstream + "/embeddings", headers=STATE.auth_headers(), json=body, timeout=120)
                self._send_raw(r.status_code, r.content)
            except Exception as e:
                self._send_json(502, {"error": str(e)})
            return

        if not path.endswith("/chat/completions"):
            self._send_json(404, {"error": "only /v1/chat/completions and /v1/embeddings supported"})
            return

        t0 = time.time()
        messages = body.get("messages") or []
        requested_max = int(body.get("max_tokens") or 4096)
        max_out = min(max(256, requested_max), STATE.max_output_reserve)
        max_prompt = max(4000, STATE.max_context - max_out - 1024)
        original_text = "\n".join(str(m.get("content") or "") for m in messages)
        original_tokens = STATE.count_tokens(original_text) + 256
        new_messages, prompt_tokens, summary = STATE.compress_messages(messages, max_prompt)
        if prompt_tokens > max_prompt:
            # Ensure hard cap even in pathological cases.
            prompt_tokens = max_prompt
        max_out = max(256, min(requested_max, STATE.max_context - prompt_tokens - 512))
        body["messages"] = new_messages
        body["model"] = STATE.model_id
        body["max_tokens"] = max_out
        body["stream"] = False
        # Keep local patch generation reliable/fast without hidden reasoning consuming the output budget.
        body.setdefault("enable_thinking", False)
        body.setdefault("reasoning_effort", "none")
        log(
            f"chat original_tokens={original_tokens} fitted_tokens={prompt_tokens} "
            f"max_context={STATE.max_context} max_out={max_out} {summary} elapsed={time.time()-t0:.2f}s"
        )
        try:
            # Serialize chat generation: one request may occupy most of the unified 256K KV cache.
            with STATE.upstream_lock:
                r = STATE.session.post(
                    STATE.upstream + "/chat/completions",
                    headers=STATE.auth_headers(),
                    json=body,
                    timeout=1800,
                )
            self._send_raw(r.status_code, r.content)
        except Exception as e:
            log(f"upstream error: {e}")
            self._send_json(502, {"error": {"message": str(e), "type": "upstream_error"}})


def main() -> None:
    global STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("SHINKA_CONTEXT_PROXY_PORT", "8899")))
    args = ap.parse_args()
    STATE = ProxyState()
    log(f"context proxy listening http://{args.host}:{args.port} -> {STATE.upstream} max_context={STATE.max_context}")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
