#!/usr/bin/env python3
"""Start/verify/restart the local Shinka context-safe LLM proxy."""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import provider_config as pc

TASK_DIR = Path(__file__).resolve().parent
REPO_ROOT = TASK_DIR.parent
VENV_PY = REPO_ROOT / ".venv-shinka" / "bin" / "python"
PROXY_SCRIPT = TASK_DIR / "context_proxy.py"
PID_PATH = TASK_DIR / "context_proxy.pid"
LOG_PATH = TASK_DIR / "logs" / "context_proxy.log"
STDOUT_LOG_PATH = TASK_DIR / "logs" / "context_proxy.stdout.log"
HEALTH_URL = "http://127.0.0.1:8899/health"


def proxy_health(timeout: float = 2.0) -> Optional[Dict[str, Any]]:
    try:
        with urllib.request.urlopen(HEALTH_URL, timeout=timeout) as r:
            if r.status == 200:
                data = json.loads(r.read().decode("utf-8", "replace"))
                if isinstance(data, dict):
                    return data
    except Exception:
        pass
    return None


def _pid_alive(pid: int) -> bool:
    if pid <= 1:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_proxy(wait_seconds: float = 5.0) -> None:
    pid = None
    try:
        pid = int(PID_PATH.read_text().strip())
    except Exception:
        pid = None
    if pid and _pid_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
        deadline = time.time() + wait_seconds
        while time.time() < deadline and _pid_alive(pid):
            time.sleep(0.2)
        if _pid_alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    try:
        PID_PATH.unlink(missing_ok=True)
    except Exception:
        pass
    # Let the port close before a replacement starts.
    time.sleep(0.4)


def ensure_proxy(env: Optional[Dict[str, str]] = None, force: bool = False, wait_seconds: float = 20.0) -> Dict[str, Any]:
    prof = pc.resolve_profile()
    health = proxy_health()
    if (
        not force
        and health
        and health.get("status") == "ok"
        and health.get("policy_version") == pc.POLICY_VERSION
        and health.get("provider") == prof["name"]
    ):
        return health
    if health is None and not force and PID_PATH.exists():
        # Stale pid that is not serving; clean it up below.
        pass
    if health is not None or force:
        stop_proxy()
    elif PID_PATH.exists():
        stop_proxy()

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    proc_env = os.environ.copy()
    proc_env.update(pc.load_dotenv_map())
    if env:
        proc_env.update(env)
    prof = pc.resolve_profile()
    proc_env["SHINKA_PROVIDER"] = prof["name"]
    proc_env["SHINKA_CONTEXT_MAX_TOKENS"] = str(prof["context_window"])
    out = STDOUT_LOG_PATH.open("a")
    proc = subprocess.Popen(
        [str(VENV_PY), str(PROXY_SCRIPT), "--port", "8899"],
        cwd=str(REPO_ROOT),
        env=proc_env,
        stdin=subprocess.DEVNULL,
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    out.close()
    try:
        PID_PATH.write_text(str(proc.pid))
    except Exception:
        pass
    deadline = time.time() + wait_seconds
    last_err = None
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"context proxy exited early rc={proc.returncode}; see {LOG_PATH}")
        h = proxy_health(timeout=1.5)
        if h and h.get("status") == "ok" and h.get("policy_version") == pc.POLICY_VERSION and h.get("provider") == prof["name"]:
            return h
        time.sleep(0.4)
    last_err = h if 'h' in locals() else None
    raise RuntimeError(f"context proxy did not become ready on {HEALTH_URL}: {last_err}")
