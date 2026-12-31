#!/usr/bin/env python3
"""Shared LLM provider profiles and context-session policy for ShinkaEvolve.

Profiles:
  unsloth : local Unsloth Studio / llama-server on 127.0.0.1:8888 (131072 context)
  nano    : Mistral 5 Nano on Colab G4 via Tailscale/OpenCode gateway (1048576 context)

The active profile is stored in logs/provider_state.json (written by shinka_switch.py).
Secrets live only in their existing local files/env vars and are never written here.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parent
LOG_DIR = TASK_DIR / "logs"
STATE_PATH = LOG_DIR / "provider_state.json"
SESSIONS_DIR = LOG_DIR / "sessions"
PROXY_URL = "http://127.0.0.1:8899/v1"
POLICY_VERSION = "shinka-context-policy-v1"
SESSION_UTILIZATION = 0.90

DEFAULT_PROFILES: Dict[str, Dict[str, Any]] = {
    "unsloth": {
        "label": "Unsloth Studio local (Ingot-VIII-35B)",
        "base_url": "http://127.0.0.1:8888/v1",
        "tokenize_url": "http://127.0.0.1:8888/tokenize",
        "model_id": "dendriteholdings/Ingot-VIII-35B",
        "api_key_env": "LOCAL_LLM_API_KEY",
        "api_key_file": None,
        "context_window": 131072,
        "session_utilization": SESSION_UTILIZATION,
        "max_output_reserve": 8192,
        "template_overhead": 1024,
        "chars_per_token_fallback": 2.2,
        # Local Unsloth/Qwen prefill can be very slow; never impose a client-side timeout.
        "request_timeout": None,
    },
    "nano": {
        "label": "Colab G4 Mistral 5 Nano over Tailscale",
        "base_url": None,
        "base_url_source": "opencode_colab_mistral",
        "tokenize_url": None,
        "model_id": "mistral-nano",
        "api_key_env": "COLAB_GATEWAY_KEY",
        "api_key_file": "~/.config/opencode/mistral-gateway-key",
        "context_window": 1048576,
        "session_utilization": SESSION_UTILIZATION,
        "max_output_reserve": 8192,
        "template_overhead": 2048,
        # No /tokenize endpoint on the gateway; use a conservative char estimate.
        "chars_per_token_fallback": 2.2,
        "request_timeout": 7200,
    },
}

DEFAULT_PROVIDER = "unsloth"
EMBED_BASE_URL = "http://127.0.0.1:8888/v1"
EMBED_MODEL_NAME = "bge-small-en-v1.5"
EMBED_MODEL_SPEC = f"local/{EMBED_MODEL_NAME}@{EMBED_BASE_URL}"


def load_dotenv_map() -> Dict[str, str]:
    values: Dict[str, str] = {}
    env_file = TASK_DIR / ".env"
    if not env_file.exists():
        return values
    for line in env_file.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip()
    return values


def _env_value(key: str, default: Optional[str] = None) -> Optional[str]:
    val = os.environ.get(key)
    if val is not None and val != "":
        return val
    return load_dotenv_map().get(key, default)


def _find_matching_brace(text: str, open_index: int) -> int:
    depth = 0
    i = open_index
    n = len(text)
    in_string = False
    escape = False
    line_comment = False
    block_comment = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if line_comment:
            if ch == "\n":
                line_comment = False
            i += 1
            continue
        if block_comment:
            if ch == "*" and nxt == "/":
                block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
        elif ch == "/" and nxt == "/":
            line_comment = True
            i += 2
            continue
        elif ch == "/" and nxt == "*":
            block_comment = True
            i += 2
            continue
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError("unterminated colab-mistral block")


def resolve_opencode_colab_base_url() -> Optional[str]:
    """Read the current colab-mistral baseURL from the shared OpenCode config."""
    cfg = Path(os.path.expanduser("~/.config/opencode/opencode.jsonc"))
    try:
        text = cfg.read_text()
    except Exception:
        return None
    m = re.search(r'"colab-mistral"\s*:\s*\{', text)
    if not m:
        return None
    try:
        open_index = text.find("{", m.start())
        close_index = _find_matching_brace(text, open_index)
        block = text[open_index : close_index + 1]
    except Exception:
        block = text[m.start() : m.start() + 2000]
    bm = re.search(r'"baseURL"\s*:\s*"(https?://[^"]+)"', block)
    if bm:
        return bm.group(1).rstrip("/")
    return None


_CONTEXT_PROBE_CACHE: Dict[str, tuple[float, Optional[int]]] = {}


def probe_server_context_window(profile: Dict[str, Any], timeout: float = 1.5) -> Optional[int]:
    """Read the actual loaded context length from an OpenAI-compatible /v1/models response.

    Unsloth Studio reports context_length (the loaded llama-server -c value) and larger
    native/VRAM-fit fields; we only trust context_length/max_model_len. Results cached 60s.
    """
    base = (profile.get("base_url") or "").rstrip("/")
    if not base:
        return None
    now = time.time()
    cached = _CONTEXT_PROBE_CACHE.get(base)
    if cached and now - cached[0] < 60.0:
        return cached[1]
    got: Optional[int] = None
    try:
        key = get_api_key(profile)
        req = urllib.request.Request(base + "/models", headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            if r.status == 200:
                data = json.loads(r.read().decode("utf-8", "replace"))
                items = data.get("data") if isinstance(data, dict) else None
                if isinstance(items, list) and items:
                    item = items[0] if isinstance(items[0], dict) else {}
                    for field in ("context_length", "max_model_len"):
                        val = item.get(field)
                        if isinstance(val, (int, float)) and val > 0:
                            got = int(val)
                            break
    except Exception:
        got = None
    _CONTEXT_PROBE_CACHE[base] = (now, got)
    return got


def get_active_profile_name() -> str:
    if STATE_PATH.exists():
        try:
            data = json.loads(STATE_PATH.read_text())
            name = str(data.get("profile") or "").strip().lower()
            if name in DEFAULT_PROFILES:
                return name
        except Exception:
            pass
    env_name = (_env_value("SHINKA_PROVIDER") or "").strip().lower()
    if env_name in DEFAULT_PROFILES:
        return env_name
    return DEFAULT_PROVIDER


def resolve_profile(name: Optional[str] = None) -> Dict[str, Any]:
    """Return a fully resolved profile (without exposing API keys)."""
    profile_name = (name or get_active_profile_name()).strip().lower()
    if profile_name not in DEFAULT_PROFILES:
        raise ValueError(f"unknown Shinka provider profile: {profile_name!r}")
    prof: Dict[str, Any] = json.loads(json.dumps(DEFAULT_PROFILES[profile_name]))
    prof["name"] = profile_name

    # State file may carry an explicit base_url override (used for nano fallback/offline config).
    state: Dict[str, Any] = {}
    if STATE_PATH.exists():
        try:
            state = json.loads(STATE_PATH.read_text())
        except Exception:
            state = {}

    if prof.get("base_url_source") == "opencode_colab_mistral":
        live = resolve_opencode_colab_base_url()
        if live:
            prof["base_url"] = live
        elif state.get("profile") == profile_name and state.get("base_url"):
            prof["base_url"] = state["base_url"]
        else:
            prof["base_url"] = _env_value("SHINKA_NANO_BASE_URL") or ""
    elif profile_name == "unsloth":
        env_upstream = _env_value("LOCAL_LLM_UPSTREAM_URL")
        if env_upstream:
            prof["base_url"] = env_upstream.rstrip("/")
        env_model = _env_value("LOCAL_LLM_MODEL_ID")
        if env_model:
            prof["model_id"] = env_model

    if state.get("profile") == profile_name and state.get("base_url") and not prof.get("base_url_source"):
        prof["base_url"] = state["base_url"]
    if prof.get("base_url"):
        prof["base_url"] = str(prof["base_url"]).rstrip("/")

    configured_ctx = int(prof.get("context_window") or 131072)
    probed_ctx = probe_server_context_window(prof) if profile_name == "unsloth" and prof.get("base_url") else None
    prof["configured_context_window"] = configured_ctx
    prof["server_context_window"] = probed_ctx
    # Never exceed either the configured limit or the server's loaded context.
    ctx = min(configured_ctx, probed_ctx) if probed_ctx else configured_ctx
    prof["context_window"] = ctx
    util = float(prof.get("session_utilization") or SESSION_UTILIZATION)
    prof["session_utilization"] = util
    prof["session_budget"] = max(1, int(ctx * util))
    reserve = int(prof.get("max_output_reserve") or 4096)
    overhead = int(prof.get("template_overhead") or 1024)
    prof["prompt_budget"] = max(1024, prof["session_budget"] - reserve - overhead)
    prof["policy_version"] = POLICY_VERSION
    prof["proxy_url"] = PROXY_URL
    prof["api_key_file"] = os.path.expanduser(prof["api_key_file"]) if prof.get("api_key_file") else None
    # Never serialize secret values in resolve results; api key is fetched separately.
    return prof


def get_api_key(profile: Dict[str, Any]) -> str:
    key_file = profile.get("api_key_file")
    if key_file:
        try:
            val = Path(key_file).read_text().strip()
            if val:
                return val
        except Exception:
            pass
    env_name = profile.get("api_key_env")
    if env_name:
        val = _env_value(env_name)
        if val:
            return val
    for fallback in ("LOCAL_OPENAI_API_KEY", "LOCAL_LLM_API_KEY"):
        val = _env_value(fallback)
        if val:
            return val
    return "local"


def active_model_spec(profile: Optional[Dict[str, Any]] = None) -> str:
    prof = profile or resolve_profile()
    model_id = prof["model_id"]
    return f"local/{model_id}@{PROXY_URL}"


def policy_summary(profile: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    prof = profile or resolve_profile()
    return {
        "provider": prof["name"],
        "label": prof.get("label"),
        "model_id": prof.get("model_id"),
        "base_url": prof.get("base_url"),
        "context_window": prof.get("context_window"),
        "configured_context_window": prof.get("configured_context_window"),
        "server_context_window": prof.get("server_context_window"),
        "session_utilization": prof.get("session_utilization"),
        "session_budget_tokens": prof.get("session_budget"),
        "prompt_budget_tokens": prof.get("prompt_budget"),
        "max_output_reserve_tokens": prof.get("max_output_reserve"),
        "template_overhead_tokens": prof.get("template_overhead"),
        "request_timeout_seconds": prof.get("request_timeout"),
        "policy_version": POLICY_VERSION,
        "proxy_url": PROXY_URL,
    }


def atomic_write(path: Path, text: str, mode: Optional[int] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text)
    if mode is not None:
        try:
            os.chmod(tmp, mode)
        except Exception:
            pass
    os.replace(tmp, path)


def write_provider_state(profile_name: str) -> Dict[str, Any]:
    profile_name = profile_name.strip().lower()
    prof = resolve_profile(profile_name)
    state = {
        "profile": profile_name,
        "updated_at": time.time(),
        "updated_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "label": prof.get("label"),
        "base_url": prof.get("base_url"),
        "model_id": prof.get("model_id"),
        "context_window": prof.get("context_window"),
        "configured_context_window": prof.get("configured_context_window"),
        "server_context_window": prof.get("server_context_window"),
        "session_utilization": prof.get("session_utilization"),
        "session_budget_tokens": prof.get("session_budget"),
        "prompt_budget_tokens": prof.get("prompt_budget"),
        "policy_version": POLICY_VERSION,
    }
    # Preserve session bookkeeping if stored in the same file (we keep it separate).
    atomic_write(STATE_PATH, json.dumps(state, indent=2) + "\n", mode=0o600)
    return state


def update_dotenv(updates: Dict[str, str]) -> None:
    """Update/add keys in shinka_task/.env while preserving all other lines and comments."""
    env_path = TASK_DIR / ".env"
    lines = env_path.read_text().splitlines() if env_path.exists() else []
    remaining = dict(updates)
    out = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                out.append(f"{key}={remaining.pop(key)}")
                continue
        out.append(line)
    for key, val in remaining.items():
        out.append(f"{key}={val}")
    atomic_write(env_path, "\n".join(out) + "\n", mode=0o600)


def session_state_path(profile_name: str) -> Path:
    return SESSIONS_DIR / f"{profile_name}.json"


def load_session_state(profile_name: str) -> Dict[str, Any]:
    p = session_state_path(profile_name)
    if p.exists():
        try:
            data = json.loads(p.read_text())
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {}


def save_session_state(profile_name: str, state: Dict[str, Any]) -> None:
    atomic_write(session_state_path(profile_name), json.dumps(state, indent=2) + "\n", mode=0o600)
