#!/usr/bin/env python3
"""Hot-reloadable dual-LLM backend configuration for the optimizer pipeline.

Reads optimizer_pipeline/llm_backends.yaml on every LLM call / relay leg
(checking mtime), so `./update_colab_url.sh <new-url>` takes effect without
restarting the daemon or losing progress.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse, urlunparse

import requests
import yaml

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
CONFIG_PATH = PIPELINE_DIR / "llm_backends.yaml"

# Context rules (aligned with the Shinka setup): local Unsloth is hard-limited to 131072.
LOCAL_CONTEXT_WINDOW = 131072
COLAB_CONTEXT_WINDOW = 1048576
SESSION_UTILIZATION = 0.90
LOCAL_PROMPT_SAFETY_MARGIN = 1024

_config_lock = threading.RLock()
_config_cache: Optional[Dict[str, Any]] = None
_config_mtime: Optional[float] = None
_token_cache: Dict[str, int] = {}
_token_lock = threading.Lock()


def normalize_base_url(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if not url:
        raise ValueError("empty base URL")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"invalid base URL: {url!r}")
    path = parsed.path.rstrip("/")
    if not path.endswith("/v1"):
        path = (path + "/v1") if path else "/v1"
    return urlunparse(parsed._replace(path=path, params="", query="", fragment=""))


def load_config(force: bool = False) -> Dict[str, Any]:
    """Return YAML config, reloading whenever the file mtime changes."""
    global _config_cache, _config_mtime
    with _config_lock:
        st = CONFIG_PATH.stat()
        if force or _config_cache is None or _config_mtime != st.st_mtime_ns:
            data = yaml.safe_load(CONFIG_PATH.read_text()) or {}
            if not isinstance(data, dict) or not isinstance(data.get("backends"), dict):
                raise ValueError(f"invalid LLM backend config: {CONFIG_PATH}")
            _config_cache = data
            _config_mtime = st.st_mtime_ns
        return _config_cache


def config_mtime() -> float:
    return CONFIG_PATH.stat().st_mtime


def get_backend(name: str, *, force_reload: bool = True) -> Dict[str, Any]:
    cfg = load_config(force=force_reload)
    name = (name or "").strip().lower()
    if name not in cfg.get("backends", {}):
        raise KeyError(f"LLM backend {name!r} not in {CONFIG_PATH}; available: {sorted(cfg.get('backends', {}))}")
    b = dict(cfg["backends"][name])
    b["name"] = name
    b["base_url"] = normalize_base_url(str(b.get("base_url", "")))
    b.setdefault("api_key", "")
    b.setdefault("model", "")
    b.setdefault("timeout_sec", 0)
    b.setdefault("max_retries", 3)
    b.setdefault("extra_headers", {}) or {}
    return b


def get_default_fallback() -> str:
    cfg = load_config(force=True)
    return str(cfg.get("default_fallback") or "local").strip().lower()


def context_window_for(name: str) -> int:
    return COLAB_CONTEXT_WINDOW if name == "colab" else LOCAL_CONTEXT_WINDOW


def session_budget_for(name: str) -> int:
    return int(context_window_for(name) * SESSION_UTILIZATION)


def backend_headers(backend: Dict[str, Any]) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if backend.get("api_key"):
        headers["Authorization"] = f"Bearer {backend['api_key']}"
    extra = backend.get("extra_headers") or {}
    if isinstance(extra, dict):
        for k, v in extra.items():
            headers[str(k)] = str(v)
    return headers


def probe_backend(name: str, *, timeout: float = 10.0) -> Tuple[bool, str]:
    """Probe <base_url>/models with auth/extra headers."""
    try:
        b = get_backend(name, force_reload=True)
        url = b["base_url"].rstrip("/") + "/models"
        r = requests.get(url, headers=backend_headers(b), timeout=timeout)
        if r.status_code == 200:
            body = r.text[:300].replace("\n", " ")
            if b.get("model") and b["model"] not in body:
                # Some endpoints format models differently; still accept 200 if JSON has data.
                try:
                    ids = [m.get("id") for m in (r.json().get("data") or []) if isinstance(m, dict)]
                except Exception:
                    ids = []
                if ids and b["model"] not in ids:
                    return False, f"HTTP 200 but model {b['model']!r} not listed: {ids[:5]}"
            return True, f"HTTP 200 {b['base_url']}"
        return False, f"HTTP {r.status_code}: {r.text[:160]}"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:180]}"


def _tokenize_url(backend: Dict[str, Any]) -> Optional[str]:
    base = backend.get("base_url", "")
    if base.endswith("/v1"):
        return base[:-3] + "/tokenize"
    return None


def count_tokens(name: str, text: str) -> int:
    """Exact tokenizer when available (local Unsloth root /tokenize), conservative fallback."""
    if not text:
        return 0
    key = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
    with _token_lock:
        if key in _token_cache:
            return _token_cache[key]
    b = get_backend(name, force_reload=True)
    n = max(1, int(len(text) / 2.2) + 1)
    tok_url = _tokenize_url(b) if name == "local" else None
    if tok_url:
        try:
            r = requests.post(
                tok_url,
                headers=backend_headers(b),
                json={"content": text},
                timeout=None if not b.get("timeout_sec") else min(300, float(b["timeout_sec"])),
            )
            if r.status_code == 200:
                data = r.json()
                toks = data.get("tokens")
                if isinstance(toks, list):
                    n = len(toks)
                elif isinstance(data.get("count"), int):
                    n = int(data["count"])
        except Exception:
            pass
    with _token_lock:
        if len(_token_cache) > 3000:
            _token_cache.clear()
        _token_cache[key] = n
    return n


def count_messages_tokens(name: str, messages: List[Dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        c = m.get("content")
        if isinstance(c, str):
            total += count_tokens(name, c)
        elif c is not None:
            total += count_tokens(name, str(c))
        total += 16
    return total


def _trim_text(name: str, text: str, max_tokens: int) -> str:
    if max_tokens <= 0:
        return ""
    if count_tokens(name, text) <= max_tokens:
        return text
    # Keep head 80% / tail 20%, line aligned.
    lo, hi = 0, len(text)
    best = 0
    for _ in range(14):
        mid = (lo + hi) // 2
        if count_tokens(name, text[:mid]) <= max_tokens:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    head = text[:best]
    if "\n" in head:
        head = head.rsplit("\n", 1)[0] + "\n"
    marker = "\n/* [truncated to fit local 90% context budget] */\n"
    if len(head) >= len(text):
        return head
    return head + marker


def fit_messages(name: str, messages: List[Dict[str, Any]], max_output_tokens: int = 4096) -> List[Dict[str, Any]]:
    """Enforce 90% context budget before sending to either backend."""
    ctx = context_window_for(name)
    budget = int(ctx * SESSION_UTILIZATION)
    max_out = max(256, min(int(max_output_tokens or 4096), budget // 4))
    prompt_budget = max(1024, budget - max_out - LOCAL_PROMPT_SAFETY_MARGIN)
    msgs = [dict(m) for m in messages]
    tokens = count_messages_tokens(name, msgs)
    if tokens <= prompt_budget:
        return msgs
    # Reduce largest messages first, preserving system prompt as much as possible.
    for _ in range(12):
        if tokens <= prompt_budget:
            break
        idx = max(
            range(len(msgs)),
            key=lambda i: count_tokens(name, str(msgs[i].get("content") or "")),
        )
        cur = count_tokens(name, str(msgs[idx].get("content") or ""))
        excess = tokens - prompt_budget + 128
        target = max(128, cur - excess)
        msgs[idx]["content"] = _trim_text(name, str(msgs[idx].get("content") or ""), target)
        tokens = count_messages_tokens(name, msgs)
    return msgs


class _DynamicCompletions:
    def __init__(self, llm: str, default_max_tokens: Optional[int] = None):
        self.llm = llm
        self.default_max_tokens = default_max_tokens

    def create(self, **kwargs: Any) -> SimpleNamespace:
        if self.default_max_tokens and "max_tokens" not in kwargs:
            kwargs["max_tokens"] = int(self.default_max_tokens)
        return chat_completion(self.llm, **kwargs)


class _DynamicChat:
    def __init__(self, llm: str, default_max_tokens: Optional[int] = None):
        self.completions = _DynamicCompletions(llm, default_max_tokens)


class _DynamicResponses:
    def __init__(self, llm: str, default_max_tokens: Optional[int] = None):
        self.llm = llm
        self.default_max_tokens = default_max_tokens

    def create(self, **kwargs: Any) -> SimpleNamespace:
        prompt = kwargs.get("input") or ""
        res = chat_completion(
            self.llm,
            messages=[{"role": "user", "content": str(prompt)}],
            max_tokens=int(self.default_max_tokens or 4096),
        )
        text = res.choices[0].message.content
        return SimpleNamespace(output_text=text, text=text)


class DynamicOpenAIClient:
    """Drop-in subset of openai.OpenAI that reloads llm_backends.yaml on every call."""

    def __init__(self, llm: str, default_max_tokens: Optional[int] = None):
        self.llm = llm
        self.default_max_tokens = default_max_tokens
        self.chat = _DynamicChat(llm, default_max_tokens)
        self.responses = _DynamicResponses(llm, default_max_tokens)


def _to_namespace(obj: Any) -> Any:
    if isinstance(obj, SimpleNamespace):
        return obj
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def _parse_chat_response(data: Dict[str, Any]) -> SimpleNamespace:
    """Convert an OpenAI-compatible JSON dict into attribute-access objects."""
    out: Dict[str, Any] = dict(data)
    choices = []
    for ch in data.get("choices") or []:
        if isinstance(ch, dict):
            ch_copy = dict(ch)
            msg = ch_copy.get("message")
            if isinstance(msg, dict):
                ch_copy["message"] = SimpleNamespace(**msg)
            choices.append(SimpleNamespace(**ch_copy))
        else:
            choices.append(ch)
    out["choices"] = choices
    if isinstance(out.get("usage"), dict):
        out["usage"] = SimpleNamespace(**out["usage"])
    return SimpleNamespace(**out)


def chat_completion(
    llm: str,
    *,
    model: Optional[str] = None,
    messages: List[Dict[str, Any]],
    max_tokens: int = 4096,
    temperature: float = 0.2,
    **kwargs: Any,
) -> SimpleNamespace:
    """Call the selected backend with hot reload, retries, context fitting, and long timeouts."""
    b = get_backend(llm, force_reload=True)
    messages = fit_messages(llm, messages, max_tokens)
    model_id = b.get("model") or model or ""
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    for k in ("top_p", "n", "stop", "presence_penalty", "frequency_penalty", "response_format"):
        if k in kwargs and kwargs[k] is not None:
            body[k] = kwargs[k]
    if llm == "local":
        body.setdefault("enable_thinking", False)
        body.setdefault("reasoning_effort", "none")
    timeout_sec = float(b.get("timeout_sec") or 0.0)
    timeout = None if timeout_sec <= 0 else timeout_sec
    attempts = max(1, int(b.get("max_retries") or 0) + 1)
    url = b["base_url"].rstrip("/") + "/chat/completions"
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            # Reload before every attempt; mid-run update_colab_url.sh takes effect here.
            b = get_backend(llm, force_reload=True)
            url = b["base_url"].rstrip("/") + "/chat/completions"
            timeout_sec = float(b.get("timeout_sec") or 0.0)
            timeout = None if timeout_sec <= 0 else timeout_sec
            r = requests.post(url, headers=backend_headers(b), json=body, timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                return _parse_chat_response(data if isinstance(data, dict) else {})
            err_text = r.text[:1000]
            # Context-too-long: shrink and retry immediately (also hot-reload safe).
            if r.status_code == 400 and any(k in err_text.lower() for k in ("context", "message too long", "exceeds")):
                b_context = get_backend(llm, force_reload=True)
                budget = max(2048, int(session_budget_for(llm) * 0.65))
                msgs = [dict(m) for m in messages]
                # Drop/truncate to 65% budget and retry once.
                for _ in range(6):
                    if count_messages_tokens(llm, msgs) <= budget - int(max_tokens) - 512:
                        break
                    idx = max(range(len(msgs)), key=lambda i: count_tokens(llm, str(msgs[i].get("content") or "")))
                    cur = count_tokens(llm, str(msgs[idx].get("content") or ""))
                    msgs[idx]["content"] = _trim_text(llm, str(msgs[idx].get("content") or ""), max(128, int(cur * 0.65)))
                body["messages"] = msgs
                last_exc = RuntimeError(f"HTTP 400 context overflow: {err_text[:300]}")
            else:
                last_exc = RuntimeError(f"HTTP {r.status_code} from {url}: {err_text[:300]}")
        except Exception as exc:
            last_exc = exc
        if attempt < attempts:
            time.sleep(min(30.0, 1.5 ** (attempt - 1)))
    raise RuntimeError(f"LLM call failed for {llm} after {attempts} attempts: {last_exc}")


def env_for_llm(llm: str) -> Dict[str, str]:
    """Environment variables exported to subprocesses so they use the selected backend."""
    b = get_backend(llm, force_reload=True)
    env = os.environ.copy()
    env.update(
        {
            "OPTIMIZER_LLM": llm,
            "LLM_API_KEY": str(b.get("api_key") or ""),
            "LLM_BASE_URL": str(b.get("base_url") or ""),
            "LLM_MODEL": str(b.get("model") or ""),
            "LLM_TIMEOUT_SEC": str(b.get("timeout_sec") or 0),
            "LLM_EXTRA_HEADERS": json.dumps(b.get("extra_headers") or {}),
        }
    )
    return env


def update_backend_url(name: str, new_url: str) -> Dict[str, Any]:
    """Atomically update backends.<name>.base_url (normalizing /v1)."""
    normalized = normalize_base_url(new_url)
    with _config_lock:
        data = load_config(force=True)
        if name not in data["backends"]:
            raise KeyError(f"unknown backend: {name}")
        data = json.loads(json.dumps(data))
        data["backends"][name]["base_url"] = normalized
        tmp = CONFIG_PATH.with_name(f".{CONFIG_PATH.name}.tmp.{os.getpid()}")
        tmp.write_text(yaml.safe_dump(data, sort_keys=False))
        os.chmod(tmp, 0o600)
        os.replace(tmp, CONFIG_PATH)
        # force next load
        load_config(force=True)
        return get_backend(name, force_reload=True)


if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    if cmd == "status":
        for n in sorted(load_config(force=True).get("backends", {})):
            b = get_backend(n)
            ok, msg = probe_backend(n, timeout=4)
            print(f"{n}: {b['base_url']} model={b['model']} timeout={b['timeout_sec']} -> {'OK' if ok else 'DOWN'} ({msg})")
    else:
        print("usage: llm_config.py [status]")
