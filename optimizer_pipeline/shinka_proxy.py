#!/usr/bin/env python3
"""Dedicated context-safe ShinkaEvolve proxy for the optimizer pipeline.

Reuses the existing `shinka_task/context_proxy.py` policy and compaction logic
(90% session budget, handover/rotation) but resolves the upstream LLM from
`optimizer_pipeline/llm_config.py` on every request so this pipeline never
bypasses context limits and picks up `update_colab_url.sh` changes live.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
SHINKA_TASK_DIR = REPO_ROOT / "shinka_task"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))
if str(SHINKA_TASK_DIR) not in sys.path:
    sys.path.insert(0, str(SHINKA_TASK_DIR))

import llm_config as lc  # noqa: E402


def run_proxy(llm: str, host: str, port: int) -> None:
    llm = llm.strip().lower()
    if llm not in ("colab", "local"):
        raise SystemExit(f"unknown llm backend: {llm!r}")

    import provider_config as pc  # noqa: E402
    import context_proxy as cp  # noqa: E402

    pc.SESSIONS_DIR = PIPELINE_DIR / "logs" / f"shinka_sessions_{llm}"
    pc.SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    cp.LOG_PATH = PIPELINE_DIR / "logs" / f"shinka_proxy_{llm}.log"
    pc.PROXY_URL = f"http://127.0.0.1:{port}/v1"

    original_resolve = pc.resolve_profile
    original_get_api_key = pc.get_api_key

    def _resolve_profile(name: Optional[str] = None) -> Dict[str, Any]:
        # Keep a valid base profile shape, then override upstream dynamically from llm_backends.yaml.
        try:
            prof = original_resolve(name)
        except Exception:
            prof = original_resolve("unsloth" if llm == "local" else "nano")
        b = lc.get_backend(llm, force_reload=True)
        backend_name = "unsloth" if llm == "local" else "nano"
        ctx = int(lc.context_window_for(llm))
        util = float(lc.SESSION_UTILIZATION)
        budget = max(1, int(ctx * util))
        reserve = int(prof.get("max_output_reserve") or 8192)
        overhead = int(prof.get("template_overhead") or 1024)
        timeout_sec = float(b.get("timeout_sec") or 0.0)
        prof.update(
            {
                "name": backend_name,
                "label": f"optimizer_pipeline/{llm}",
                "base_url": b["base_url"],
                "model_id": b.get("model") or prof.get("model_id") or "",
                "context_window": ctx,
                "configured_context_window": ctx,
                "server_context_window": None,
                "session_utilization": util,
                "session_budget": budget,
                "prompt_budget": max(1024, budget - reserve - overhead),
                "request_timeout": None if timeout_sec <= 0 else timeout_sec,
                "tokenize_url": ("http://127.0.0.1:8888/tokenize" if llm == "local" else None),
                "proxy_url": f"http://127.0.0.1:{port}/v1",
                "_pipeline_api_key": str(b.get("api_key") or ""),
                "_pipeline_extra_headers": dict(b.get("extra_headers") or {}),
            }
        )
        return prof

    def _get_api_key(profile: Dict[str, Any]) -> str:
        if profile.get("_pipeline_api_key"):
            return str(profile["_pipeline_api_key"])
        return original_get_api_key(profile)

    pc.resolve_profile = _resolve_profile  # type: ignore[assignment]
    pc.get_api_key = _get_api_key  # type: ignore[assignment]

    # context_proxy.main() parses --port from sys.argv.
    sys.argv = [str(Path(__file__).resolve()), "--host", host, "--port", str(port)]
    cp.main()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", default=os.environ.get("OPTIMIZER_LLM", "local"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8901)
    args = ap.parse_args()
    run_proxy(args.llm, args.host, args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
