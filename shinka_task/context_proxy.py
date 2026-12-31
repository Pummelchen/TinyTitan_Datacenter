#!/usr/bin/env python3
"""Context-safe OpenAI-compatible gateway for ShinkaEvolve.

Routes requests to the active LLM provider profile (Unsloth local or Colab G4
Mistral 5 Nano over Tailscale), enforces a 90% session context budget, and
auto-compacts oversized prompts (rotating complete genome files with an omitted
file index). If a request still overflows or the upstream rejects the context,
the proxy writes a proper handover document, starts a new logical LLM session,
retries with a tighter budget, and never lets a "Message too long" 400 escape
to ShinkaEvolve.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

TASK_DIR = Path(__file__).resolve().parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

import provider_config as pc  # noqa: E402

LOG_PATH = TASK_DIR / "logs" / "context_proxy.log"
MAX_OUTPUT_HARD_CAP = 16384
CODE_BLOCK_RE = re.compile(r"(```[A-Za-z0-9_+.-]*\n)(.*?)(```)", re.DOTALL)
FILE_HEADER_RE = re.compile(r"^=== FILE: (.+?) ===\s*$", re.MULTILINE)
CONTEXT_ERROR_RE = re.compile(
    r"(message too long|exceeds (?:the )?.*context window|maximum context length|"
    r"context length exceeded|prompt is too long|too many tokens|input is too long)",
    re.IGNORECASE,
)
_SESSION_LOCK = threading.RLock()
_UPSTREAM_LOCKS: Dict[str, threading.Lock] = {}
_UPSTREAM_LOCKS_LOCK = threading.Lock()
_ROTATION_COUNTER = 0
_ROTATION_LOCK = threading.Lock()


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a") as f:
            f.write(line + "\n")
    except Exception:
        pass
    print(line, flush=True)


def upstream_lock(profile_name: str) -> threading.Lock:
    with _UPSTREAM_LOCKS_LOCK:
        lock = _UPSTREAM_LOCKS.get(profile_name)
        if lock is None:
            lock = threading.Lock()
            _UPSTREAM_LOCKS[profile_name] = lock
        return lock


def is_context_error(status_code: int, body: bytes) -> bool:
    if status_code != 400 and status_code != 413 and status_code != 422:
        return False
    text = body.decode("utf-8", "replace")[:4000]
    return bool(CONTEXT_ERROR_RE.search(text))


class TokenCounter:
    """Exact tokenizer when the provider exposes /tokenize, conservative chars/token fallback."""

    def __init__(self, profile: Dict[str, Any]):
        self.profile = profile
        self.base_url = (profile.get("base_url") or "").rstrip("/")
        self.tokenize_url = profile.get("tokenize_url")
        self.api_key = pc.get_api_key(profile)
        self.fallback_cpt = float(profile.get("chars_per_token_fallback") or 2.2)
        self.timeout = profile.get("request_timeout")
        self._cache: Dict[str, int] = {}
        self._lock = threading.Lock()
        self.session = requests.Session()

    def count(self, text: str) -> int:
        if not text:
            return 0
        key = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        n_est = max(1, int(len(text) / self.fallback_cpt) + 1)
        count = n_est
        if self.tokenize_url:
            try:
                r = self.session.post(
                    self.tokenize_url,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"content": text},
                    timeout=self.timeout,
                )
                if r.status_code == 200:
                    data = r.json()
                    toks = data.get("tokens")
                    if isinstance(toks, list):
                        count = len(toks)
                    elif isinstance(data.get("count"), int):
                        count = int(data["count"])
            except Exception:
                count = n_est
        count = max(0, int(count))
        with self._lock:
            if len(self._cache) > 4000:
                self._cache.clear()
            self._cache[key] = count
        return count

    def count_messages(self, messages: List[Dict[str, Any]]) -> int:
        total = 0
        for msg in messages:
            content = msg.get("content")
            if isinstance(content, str):
                total += self.count(content)
            elif content is not None:
                total += self.count(str(content))
            total += 16
        return total


class MessageCompactor:
    def __init__(self, counter: TokenCounter):
        self.counter = counter

    def _next_offset(self) -> int:
        global _ROTATION_COUNTER
        with _ROTATION_LOCK:
            val = _ROTATION_COUNTER
            _ROTATION_COUNTER += 1
        return val

    def extract_files(self, block: str) -> List[Tuple[str, str]]:
        matches = list(FILE_HEADER_RE.finditer(block))
        if not matches:
            return []
        files: List[Tuple[str, str]] = []
        for idx, m in enumerate(matches):
            path = m.group(1).strip()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(block)
            body = block[start:end]
            body = re.sub(r"\n?//\s*EVOLVE-BLOCK-END\s*\n?\s*$", "\n", body)
            if not body.endswith("\n"):
                body += "\n"
            files.append((path, body))
        return files

    def trim_text_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        if self.counter.count(text) <= max_tokens:
            return text
        # Head+tail preservation works better for repair prompts and code files.
        budget = max(64, max_tokens - 32)
        approx_chars = max(256, int(budget * max(1.0, self.counter.fallback_cpt) * 0.85))
        if len(text) <= approx_chars:
            approx_chars = len(text) // 2
        lo, hi = 64, min(len(text), approx_chars * 2)
        best = ""
        for _ in range(12):
            mid = (lo + hi) // 2
            if mid <= 0:
                break
            cand = text[:mid]
            if self.counter.count(cand) <= budget:
                best = cand
                lo = mid + 1
            else:
                hi = mid - 1
            if lo > hi or hi - lo < 32:
                break
        if not best:
            best = text[: max(64, int(budget * self.counter.fallback_cpt * 0.5))]
            best = best.rsplit("\n", 1)[0] if "\n" in best else best
        if len(best) >= len(text):
            return text
        marker = "\n// [truncated by Shinka context policy]\n"
        allowed = max_tokens - self.counter.count(marker)
        if allowed <= 0:
            return marker.strip()
        # Preserve tail too if useful: keep 80% head, 20% tail.
        head_budget = max(32, int(allowed * 0.8))
        tail_budget = max(0, int(allowed * 0.2))
        head = self.trim_head_only(text, head_budget)
        tail = ""
        if tail_budget >= 32 and len(text) > len(head):
            tail = self.trim_tail_only(text, tail_budget)
        result = head + marker + tail
        if self.counter.count(result) > max_tokens:
            return self.trim_head_only(text, max_tokens) + marker
        return result

    def trim_head_only(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        if self.counter.count(text) <= max_tokens:
            return text
        lo, hi = 0, len(text)
        best = 0
        for _ in range(14):
            mid = (lo + hi) // 2
            cand = text[:mid]
            if self.counter.count(cand) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        cand = text[:best]
        if "\n" in cand:
            cand = cand.rsplit("\n", 1)[0] + "\n"
        return cand

    def trim_tail_only(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        if self.counter.count(text) <= max_tokens:
            return text
        lo, hi = 0, len(text)
        best = 0
        for _ in range(14):
            mid = (lo + hi) // 2
            cand = text[-mid:] if mid else ""
            if self.counter.count(cand) <= max_tokens:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        cand = text[-best:] if best else ""
        if "\n" in cand:
            cand = cand.split("\n", 1)[-1]
            if "\n" in cand:
                cand = "\n" + cand
        return cand

    def compress_genome_block(self, block: str, budget_tokens: int, offset_seed: int) -> Tuple[str, Dict[str, Any]]:
        files = self.extract_files(block)
        info: Dict[str, Any] = {"selected": [], "omitted": [], "truncated": False, "total_files": 0}
        if not files:
            trimmed = self.trim_text_to_tokens(block, budget_tokens)
            info["truncated"] = trimmed != block
            info["selected"] = ["<raw>"] if trimmed else []
            return trimmed, info

        info["total_files"] = len(files)
        measured = [(path, body, self.counter.count(body)) for path, body in files]
        total_tokens = sum(t for _, _, t in measured) + 64 * len(measured)
        if total_tokens <= budget_tokens:
            info["selected"] = [p for p, _, _ in measured]
            info["shape"] = f"all {len(files)}/{len(files)} files"
            return block, info

        header_reserve = 160
        file_overhead = 16
        remaining = max(256, budget_tokens - header_reserve)
        selected: List[Tuple[str, str, int]] = []
        idx = offset_seed % len(measured)
        for _ in range(len(measured)):
            path, body, tok = measured[idx % len(measured)]
            idx += 1
            need = tok + file_overhead
            if need <= remaining:
                selected.append((path, body, tok))
                remaining -= need
            elif not selected and remaining > 512:
                prefix = self.trim_head_only(body, max(128, remaining - 64))
                selected.append((path, prefix + "\n// [truncated by Shinka context policy]\n", remaining))
                remaining = 0
                info["truncated"] = True
            if remaining < 256:
                break

        if not selected:
            path, body, _ = min(measured, key=lambda x: x[2])
            head = self.trim_head_only(body, max(128, budget_tokens - 256))
            selected = [(path, head + "\n// [truncated by Shinka context policy]\n", budget_tokens)]
            info["truncated"] = True

        def build_block(items: List[Tuple[str, str, int]], all_paths: List[str]) -> str:
            chosen = [p for p, _, _ in items]
            omitted = [p for p in all_paths if p not in set(chosen)]
            omitted_txt = ", ".join(omitted[:40])
            if len(omitted) > 40:
                omitted_txt += f", ... (+{len(omitted) - 40} more)"
            header = (
                "// EVOLVE-BLOCK-START\n"
                f"// [shinka-auto-compact] showing {len(items)}/{len(all_paths)} complete engine files "
                f"(rotating subset) to stay under the provider's 90% session budget; "
                "only edit listed files; do not delete unlisted files.\n"
            )
            if omitted_txt:
                header += f"// omitted files: {omitted_txt}\n"
            parts = [header]
            for path, body, _ in items:
                parts.append(f"=== FILE: {path} ===\n")
                parts.append(body if body.endswith("\n") else body + "\n")
            parts.append("// EVOLVE-BLOCK-END\n")
            return "".join(parts)

        all_paths = [p for p, _, _ in measured]
        chosen_text = build_block(selected, all_paths)
        # Drop files from the end until the exact token count fits the block budget.
        while self.counter.count(chosen_text) > budget_tokens and len(selected) > 1:
            selected.pop()
            chosen_text = build_block(selected, all_paths)
        if self.counter.count(chosen_text) > budget_tokens:
            # Header + one file still too large: hard trim.
            chosen_text = self.trim_text_to_tokens(chosen_text, budget_tokens)
            info["truncated"] = True
        info["selected"] = [p for p, _, _ in selected]
        info["omitted"] = [p for p in all_paths if p not in set(info["selected"])]
        info["shape"] = f"subset {len(selected)}/{len(files)} files"
        return chosen_text, info

    def compact_messages(
        self,
        messages: List[Dict[str, Any]],
        prompt_budget: int,
        handover_note: str = "",
    ) -> Dict[str, Any]:
        original_tokens = self.counter.count_messages(messages)
        base_messages: List[Dict[str, Any]] = []
        for msg in messages:
            m = dict(msg)
            if isinstance(m.get("content"), str):
                m["content"] = str(m["content"])
            elif m.get("content") is not None:
                m["content"] = str(m["content"])
            base_messages.append(m)

        if handover_note:
            # Attach a compact handover preamble to the system message (or create one).
            found = False
            for m in base_messages:
                if m.get("role") == "system" and isinstance(m.get("content"), str):
                    m["content"] = handover_note.rstrip() + "\n\n" + m["content"]
                    found = True
                    break
            if not found:
                base_messages.insert(0, {"role": "system", "content": handover_note.rstrip()})

        with_note_tokens = self.counter.count_messages(base_messages)
        if with_note_tokens <= prompt_budget:
            return {
                "messages": base_messages,
                "prompt_tokens": with_note_tokens,
                "original_tokens": original_tokens,
                "compacted": False,
                "summary": "passthrough",
                "selected_files": [],
                "omitted_files": [],
                "blocks": 0,
                "attempts": 0,
            }

        def has_genome(content: str) -> bool:
            return "=== FILE:" in content

        blocks = 0
        for m in base_messages:
            c = m.get("content")
            if isinstance(c, str):
                for match in CODE_BLOCK_RE.finditer(c):
                    if has_genome(match.group(2)):
                        blocks += 1

        def build(per_block: int) -> Tuple[List[Dict[str, Any]], int, List[Dict[str, Any]]]:
            new_messages = []
            infos: List[Dict[str, Any]] = []
            block_counter = 0
            for m in base_messages:
                msg = dict(m)
                content = msg.get("content")
                if isinstance(content, str) and has_genome(content):
                    def repl(match: re.Match) -> str:
                        nonlocal block_counter
                        body = match.group(2)
                        if not has_genome(body):
                            return match.group(0)
                        offset = self._next_offset() + block_counter
                        block_counter += 1
                        try:
                            compressed, info = self.compress_genome_block(body, per_block, offset)
                        except Exception:
                            compressed = self.trim_text_to_tokens(body, max(256, per_block - 128))
                            info = {"selected": [], "omitted": [], "truncated": True, "shape": "trimmed"}
                        infos.append(info)
                        return match.group(1) + compressed + match.group(3)

                    msg["content"] = CODE_BLOCK_RE.sub(repl, content)
                new_messages.append(msg)
            tokens = self.counter.count_messages(new_messages)
            return new_messages, tokens, infos

        if blocks == 0:
            # Generic oversized prompt (repair/summarizer/etc.): token-aware truncation.
            new_messages = []
            remaining = max(256, prompt_budget)
            per_msg_base = max(256, remaining // max(1, len(base_messages)))
            for idx, m in enumerate(base_messages):
                msg = dict(m)
                c = msg.get("content")
                if isinstance(c, str):
                    # Keep system prompt large enough; trim the biggest user/assistant content.
                    budget = remaining if idx == len(base_messages) - 1 else min(per_msg_base, remaining)
                    msg["content"] = self.trim_text_to_tokens(c, budget)
                new_messages.append(msg)
            tokens = self.counter.count_messages(new_messages)
            # Final reduction if totals still exceed due to overhead/multiple messages.
            for _ in range(6):
                if tokens <= prompt_budget:
                    break
                new_messages = [dict(m) for m in new_messages]
                # Reduce the largest content message first.
                idx = max(
                    range(len(new_messages)),
                    key=lambda i: self.counter.count(str(new_messages[i].get("content") or "")),
                )
                excess = tokens - prompt_budget + 128
                cur = self.counter.count(str(new_messages[idx].get("content") or ""))
                target = max(128, cur - excess)
                new_messages[idx]["content"] = self.trim_text_to_tokens(
                    str(new_messages[idx].get("content") or ""), target
                )
                tokens = self.counter.count_messages(new_messages)
            return {
                "messages": new_messages,
                "prompt_tokens": tokens,
                "original_tokens": original_tokens,
                "compacted": True,
                "summary": "truncated-generic",
                "selected_files": [],
                "omitted_files": [],
                "blocks": 0,
                "attempts": 1,
            }

        per_block = max(1200, (prompt_budget - 7000) // max(1, blocks))
        best = None
        attempts = 0
        for _ in range(8):
            attempts += 1
            new_messages, tokens, infos = build(per_block)
            best = (new_messages, tokens, infos, per_block)
            if tokens <= prompt_budget:
                break
            scale = (prompt_budget - 2000) / max(1, tokens)
            new_per_block = int(per_block * max(0.35, min(0.95, scale)) * 0.95)
            if new_per_block >= per_block:
                new_per_block = int(per_block * 0.8)
            per_block = max(600, new_per_block)
            if per_block <= 600 and attempts >= 4:
                break

        new_messages, tokens, infos, used_per_block = best  # type: ignore[misc]
        if tokens > prompt_budget:
            # Hard token-aware trim, preserving message roles.
            for _ in range(10):
                if tokens <= prompt_budget:
                    break
                new_messages = [dict(m) for m in new_messages]
                idx = max(
                    range(len(new_messages)),
                    key=lambda i: self.counter.count(str(new_messages[i].get("content") or "")),
                )
                cur = self.counter.count(str(new_messages[idx].get("content") or ""))
                excess = tokens - prompt_budget + 256
                target = max(256, cur - excess)
                new_messages[idx]["content"] = self.trim_text_to_tokens(
                    str(new_messages[idx].get("content") or ""), target
                )
                tokens = self.counter.count_messages(new_messages)

        selected: List[str] = []
        omitted: List[str] = []
        shapes: List[str] = []
        for info in infos:
            for p in info.get("selected", []):
                if p not in selected:
                    selected.append(p)
            for p in info.get("omitted", []):
                if p not in omitted and p not in selected:
                    omitted.append(p)
            if info.get("shape"):
                shapes.append(info["shape"])
        summary = "; ".join(shapes[:4]) if shapes else "genome-compacted"
        if len(shapes) > 4:
            summary += f"; +{len(shapes) - 4} more blocks"
        return {
            "messages": new_messages,
            "prompt_tokens": tokens,
            "original_tokens": original_tokens,
            "compacted": True,
            "summary": summary,
            "selected_files": selected,
            "omitted_files": omitted,
            "blocks": blocks,
            "attempts": attempts,
            "per_block_budget": used_per_block,
        }


class SessionManager:
    def __init__(self, profile_name: str):
        self.profile_name = profile_name
        self.state = pc.load_session_state(profile_name)
        if not self.state.get("session_id"):
            self.state = {
                "profile": profile_name,
                "session_id": 1,
                "created_at": time.time(),
                "session_started_at": time.time(),
                "requests": 0,
                "compactions": 0,
                "sessions_started": 1,
                "last_request_at": None,
                "last_original_tokens": 0,
                "last_prompt_tokens": 0,
                "last_total_tokens": 0,
                "last_compact_summary": "",
            }

    def save(self) -> None:
        self.state["profile"] = self.profile_name
        self.state["updated_at"] = time.time()
        pc.save_session_state(self.profile_name, self.state)

    def latest_handover_path(self) -> Path:
        return pc.SESSIONS_DIR / f"{self.profile_name}-latest-handover.md"

    def start_new_session(
        self,
        reason: str,
        stats: Dict[str, Any],
        profile: Dict[str, Any],
        messages: List[Dict[str, Any]],
    ) -> str:
        """Write a handover document, rotate the logical session, and return a compact note."""
        with _SESSION_LOCK:
            self.state = pc.load_session_state(self.profile_name) or self.state
            old_id = int(self.state.get("session_id") or 1)
            pc.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
            handover_path = pc.SESSIONS_DIR / f"{self.profile_name}-session-{old_id}-handover.md"
            snippet = ""
            try:
                for m in reversed(messages):
                    c = m.get("content")
                    if isinstance(c, str) and c.strip():
                        snippet = re.sub(r"\s+", " ", c.strip()[:900])
                        break
            except Exception:
                snippet = ""
            selected = stats.get("selected_files") or []
            omitted = stats.get("omitted_files") or []
            text = "\n".join(
                [
                    f"# Shinka LLM session handover — {self.profile_name} session {old_id}",
                    "",
                    f"- Written: {time.strftime('%Y-%m-%d %H:%M:%S')}",
                    f"- Provider: {profile.get('label')} (model `{profile.get('model_id')}`)",
                    f"- Reason for new session: {reason}",
                    f"- Context window: {profile.get('context_window')} tokens; 90% session budget: {profile.get('session_budget')} tokens",
                    f"- Previous session: requests={self.state.get('requests', 0)}, compactions={self.state.get('compactions', 0)}, "
                    f"last original={self.state.get('last_original_tokens', 0)}, last prompt={self.state.get('last_prompt_tokens', 0)}, "
                    f"last total={self.state.get('last_total_tokens', 0)}",
                    f"- Last compaction: {stats.get('summary') or self.state.get('last_compact_summary') or 'n/a'}",
                    f"- Genome files shown in last request ({len(selected)}): {', '.join(selected[:80]) or 'n/a'}",
                    f"- Genome files omitted in last request ({len(omitted)}): {', '.join(omitted[:80]) or 'n/a'}",
                    "",
                    "## Continuation note",
                    "",
                    "ShinkaEvolve state persists in programs.sqlite, the results directory and the candidate workspace. "
                    "Do not delete or treat omitted genome files as removed; use the evolution database and current parent "
                    "program as the source of truth and continue generating/evaluating candidates for TTDD v3. "
                    "The previous transcript was auto-compacted to keep prompt+completion below 90% of the provider's "
                    "context window. This new logical session inherits the persistent Shinka state and the handover above.",
                    "",
                    "## Last prompt excerpt (truncated)",
                    "",
                    snippet or "(unavailable)",
                    "",
                ]
            )
            pc.atomic_write(handover_path, text, mode=0o600)
            pc.atomic_write(self.latest_handover_path(), text, mode=0o600)
            new_id = old_id + 1
            self.state.update(
                {
                    "session_id": new_id,
                    "session_started_at": time.time(),
                    "requests": 0,
                    "compactions": 0,
                    "sessions_started": int(self.state.get("sessions_started") or 1) + 1,
                    "needs_handover_note": False,
                    "last_handover_reason": reason,
                    "last_handover_path": str(handover_path),
                }
            )
            self.save()
            note = (
                "[Shinka LLM session handover] Previous LLM session "
                f"{old_id} reached its context limit ({reason}); this is new session {new_id}. "
                "Persistent Shinka state (programs.sqlite, results, workspace) carries all evaluated "
                "programs and scores; continue from that state. Handover document: "
                f"{handover_path}. Previous compaction: {stats.get('summary') or 'n/a'}."
            )
            return note

    def consume_handover_note(self) -> str:
        if self.state.get("needs_handover_note"):
            self.state["needs_handover_note"] = False
            self.save()
            path = self.state.get("last_handover_path")
            reason = self.state.get("last_handover_reason", "context limit")
            if path and Path(path).exists():
                try:
                    txt = Path(path).read_text()
                    # Keep a compact handover excerpt (not the full prompt excerpt).
                    lines = txt.splitlines()
                    keep = [ln for ln in lines if ln.startswith("- ") or ln.startswith("# ")][:12]
                    excerpt = "\n".join(keep)[:1400]
                    return (
                        f"[Shinka LLM session handover] This is a fresh LLM session after the previous one reached "
                        f"its context limit ({reason}). Persistent Shinka state (programs.sqlite, results, workspace) "
                        f"carries forward; continue from it. Handover summary:\n{excerpt}\n"
                    )
                except Exception:
                    pass
            return (
                f"[Shinka LLM session handover] New LLM session after context limit ({reason}); "
                "continue from the persistent Shinka database/workspace.\n"
            )
        return ""


class ProxyState:
    def __init__(self) -> None:
        self.session = requests.Session()
        self._counters: Dict[str, TokenCounter] = {}
        self._counters_lock = threading.Lock()

    def profile(self) -> Dict[str, Any]:
        return pc.resolve_profile()

    def counter(self, profile: Dict[str, Any]) -> TokenCounter:
        key = f"{profile['name']}|{profile.get('tokenize_url') or ''}|{profile.get('model_id')}"
        with self._counters_lock:
            counter = self._counters.get(key)
            if counter is None:
                counter = TokenCounter(profile)
                self._counters[key] = counter
            return counter

    def forwards_embeddings(self, body: bytes) -> Tuple[int, bytes, str]:
        key = ""
        for name in ("LOCAL_LLM_API_KEY", "LOCAL_OPENAI_API_KEY", "OPENAI_API_KEY"):
            key = pc._env_value(name) or ""
            if key:
                break
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        r = self.session.post(pc.EMBED_BASE_URL.rstrip("/") + "/embeddings", headers=headers, data=body, timeout=None)
        return r.status_code, r.content, r.headers.get("Content-Type", "application/json")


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
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def _send_raw(self, code: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def do_GET(self) -> None:
        assert STATE is not None
        path = self.path.split("?", 1)[0].rstrip("/")
        if path in ("/health", "/v1/health"):
            try:
                prof = STATE.profile()
                summary = pc.policy_summary(prof)
                sess = pc.load_session_state(prof["name"])
                summary["status"] = "ok"
                summary["session"] = {
                    "session_id": sess.get("session_id", 1),
                    "requests": sess.get("requests", 0),
                    "compactions": sess.get("compactions", 0),
                    "last_original_tokens": sess.get("last_original_tokens", 0),
                    "last_prompt_tokens": sess.get("last_prompt_tokens", 0),
                    "last_total_tokens": sess.get("last_total_tokens", 0),
                }
                summary["handover_path"] = str(pc.SESSIONS_DIR / f"{prof['name']}-latest-handover.md")
                self._send_json(200, summary)
            except Exception as exc:
                self._send_json(500, {"status": "error", "error": str(exc)})
            return
        if path.endswith("/models") or path == "/models":
            try:
                prof = STATE.profile()
                base = (prof.get("base_url") or "").rstrip("/")
                if not base:
                    self._send_json(503, {"error": "active provider has no base_url"})
                    return
                r = STATE.session.get(
                    base + "/models",
                    headers={"Authorization": f"Bearer {pc.get_api_key(prof)}"},
                    timeout=prof.get("request_timeout"),
                )
                self._send_raw(r.status_code, r.content, r.headers.get("Content-Type", "application/json"))
            except Exception as exc:
                self._send_json(502, {"error": str(exc)})
            return
        self._send_json(404, {"error": "not found"})

    def _upstream_chat(
        self,
        profile: Dict[str, Any],
        body: Dict[str, Any],
        messages: List[Dict[str, Any]],
        max_out: int,
    ) -> requests.Response:
        base = (profile.get("base_url") or "").rstrip("/")
        if not base:
            raise RuntimeError("active provider base_url is not configured/reachable")
        up_body = {
            "model": profile.get("model_id"),
            "messages": messages,
            "max_tokens": max_out,
            "stream": False,
        }
        for key in ("temperature", "top_p", "n", "presence_penalty", "frequency_penalty", "stop"):
            if key in body:
                up_body[key] = body[key]
        if profile["name"] == "unsloth":
            up_body.setdefault("enable_thinking", False)
            up_body.setdefault("reasoning_effort", "none")
        else:
            # Mistral Nano vLLM does not need llama.cpp-only switches.
            if body.get("reasoning_effort") not in (None, "", "none", "disabled"):
                up_body["reasoning_effort"] = body["reasoning_effort"]
        headers = {
            "Authorization": f"Bearer {pc.get_api_key(profile)}",
            "Content-Type": "application/json",
        }
        timeout = profile.get("request_timeout")
        with upstream_lock(profile["name"]):
            return STATE.session.post(
                base + "/chat/completions",
                headers=headers,
                json=up_body,
                timeout=timeout,
            )

    def do_POST(self) -> None:
        assert STATE is not None
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        path = self.path.split("?", 1)[0].rstrip("/")
        if path.endswith("/embeddings"):
            try:
                code, content, ctype = STATE.forwards_embeddings(raw)
                self._send_raw(code, content, ctype)
            except Exception as exc:
                self._send_json(502, {"error": {"message": str(exc), "type": "embedding_error"}})
            return
        if not path.endswith("/chat/completions"):
            self._send_json(404, {"error": "only /v1/chat/completions and /v1/embeddings supported"})
            return
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            self._send_json(400, {"error": f"invalid JSON: {exc}"})
            return

        t0 = time.time()
        try:
            profile = STATE.profile()
        except Exception as exc:
            self._send_json(500, {"error": f"provider config error: {exc}"})
            return
        prof_name = profile["name"]
        if not profile.get("base_url"):
            self._send_json(503, {
                "error": {
                    "message": f"provider {prof_name!r} has no base_url; update OpenCode colab-mistral URL or start/recover Nano",
                    "type": "provider_unavailable",
                }
            })
            return

        messages = body.get("messages") or []
        if not isinstance(messages, list):
            self._send_json(400, {"error": "messages must be a list"})
            return

        requested_max = int(body.get("max_tokens") or body.get("max_output_tokens") or 4096)
        requested_max = max(256, min(requested_max, MAX_OUTPUT_HARD_CAP))
        reserve = min(requested_max, int(profile.get("max_output_reserve") or 8192))
        reserve = max(reserve, min(requested_max, int(profile.get("max_output_reserve") or 8192)))
        reserve = min(reserve, MAX_OUTPUT_HARD_CAP)
        overhead = int(profile.get("template_overhead") or 1024)
        session_budget = int(profile["session_budget"])
        prompt_budget = max(1024, session_budget - reserve - overhead)

        counter = STATE.counter(profile)
        compactor = MessageCompactor(counter)

        with _SESSION_LOCK:
            session_mgr = SessionManager(prof_name)
            handover_note = session_mgr.consume_handover_note()

        original_tokens = counter.count_messages(messages)
        compact = compactor.compact_messages(messages, prompt_budget, handover_note=handover_note)
        attempts = 0
        new_session_ids: List[int] = []
        status_code = 0
        response_bytes = b""
        response_content_type = "application/json"
        last_error_text = ""

        # Budget factors used only when the upstream still claims context overflow.
        budget_factors = [1.0, 0.72, 0.52, 0.36]
        max_out = min(requested_max, reserve)
        current_budget = prompt_budget
        current_compact = compact

        for attempt, factor in enumerate(budget_factors, start=1):
            attempts = attempt
            if factor != 1.0:
                current_budget = max(2048, int(prompt_budget * factor))
                current_compact = compactor.compact_messages(messages, current_budget, handover_note=handover_note)
            max_out = max(256, min(requested_max, reserve, session_budget - current_compact["prompt_tokens"] - overhead))
            try:
                r = self._upstream_chat(profile, body, current_compact["messages"], max_out)
                status_code = r.status_code
                response_bytes = r.content
                response_content_type = r.headers.get("Content-Type", "application/json")
            except Exception as exc:
                log(f"upstream-error provider={prof_name} attempt={attempt} err={type(exc).__name__}: {str(exc)[:300]}")
                self._send_json(502, {"error": {"message": str(exc), "type": "upstream_error"}})
                return

            if is_context_error(status_code, response_bytes):
                last_error_text = response_bytes.decode("utf-8", "replace")[:800]
                log(
                    f"context-overflow provider={prof_name} attempt={attempt} status={status_code} "
                    f"fitted_tokens={current_compact['prompt_tokens']} budget={current_budget} "
                    f"upstream_said={last_error_text.replace(chr(10), ' ')[:300]}"
                )
                if attempt == len(budget_factors):
                    break
                with _SESSION_LOCK:
                    session_mgr = SessionManager(prof_name)
                    reason = f"upstream context limit after attempt {attempt} (fitted {current_compact['prompt_tokens']} tokens)"
                    handover_note = session_mgr.start_new_session(
                        reason, current_compact, profile, current_compact["messages"]
                    )
                    new_session_ids.append(int(session_mgr.state.get("session_id") or 0))
                # Retry with the next lower budget factor and the fresh handover preamble.
                continue
            break

        if is_context_error(status_code, response_bytes):
            log(
                f"context-overflow-final provider={prof_name} session={session_mgr.state.get('session_id')} "
                f"status={status_code} error={last_error_text[:200]}"
            )
            # Still return JSON error so Shinka sees the failure, but this path should be unreachable.
            self._send_raw(status_code, response_bytes, response_content_type)
            return

        # Update session bookkeeping.
        actual_prompt = 0
        actual_completion = 0
        actual_total = 0
        try:
            resp_json = json.loads(response_bytes.decode("utf-8", "replace"))
            usage = resp_json.get("usage") or {}
            actual_prompt = int(usage.get("prompt_tokens") or 0)
            actual_completion = int(usage.get("completion_tokens") or 0)
            actual_total = int(usage.get("total_tokens") or (actual_prompt + actual_completion))
        except Exception:
            pass
        with _SESSION_LOCK:
            session_mgr = SessionManager(prof_name)
            session_mgr.state["requests"] = int(session_mgr.state.get("requests") or 0) + 1
            if current_compact.get("compacted"):
                session_mgr.state["compactions"] = int(session_mgr.state.get("compactions") or 0) + 1
            session_mgr.state["last_request_at"] = time.time()
            session_mgr.state["last_original_tokens"] = original_tokens
            session_mgr.state["last_prompt_tokens"] = current_compact["prompt_tokens"]
            session_mgr.state["last_total_tokens"] = actual_total or (current_compact["prompt_tokens"] + max_out)
            session_mgr.state["last_compact_summary"] = current_compact.get("summary") or ""
            session_mgr.state["last_usage_prompt_tokens"] = actual_prompt
            session_mgr.state["last_usage_completion_tokens"] = actual_completion
            session_mgr.save()
            session_id = int(session_mgr.state.get("session_id") or 1)

        log(
            f"chat provider={prof_name} session={session_id} status={status_code} "
            f"original_tokens={original_tokens} fitted_tokens={current_compact['prompt_tokens']} "
            f"context_window={profile.get('context_window')} session_budget={session_budget} "
            f"prompt_budget={prompt_budget} max_out={max_out} attempts={attempts} "
            f"compacted={current_compact.get('compacted')} {current_compact.get('summary')} "
            f"actual_prompt={actual_prompt} actual_completion={actual_completion} "
            f"new_sessions={new_session_ids} elapsed={time.time() - t0:.2f}s"
        )
        self._send_raw(status_code, response_bytes, response_content_type)


def main() -> None:
    global STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("SHINKA_CONTEXT_PROXY_PORT", "8899")))
    args = ap.parse_args()
    STATE = ProxyState()
    prof = STATE.profile()
    log(
        f"context proxy listening http://{args.host}:{args.port} policy={pc.POLICY_VERSION} "
        f"provider={prof['name']} model={prof['model_id']} upstream={prof.get('base_url')} "
        f"context_window={prof['context_window']} session_utilization={prof['session_utilization']} "
        f"session_budget={prof['session_budget']} prompt_budget={prof['prompt_budget']}"
    )
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.serve_forever()


if __name__ == "__main__":
    main()
