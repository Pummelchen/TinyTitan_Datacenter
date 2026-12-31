#!/usr/bin/env python3
"""Simple LLM provider switch for ShinkaEvolve.

Usage:
  ./shinka_switch status      # show active provider, limits and endpoint reachability
  ./shinka_switch unsloth     # use local Unsloth Studio (131072 ctx, 90% budget = 117964)
  ./shinka_switch nano        # use Colab G4 Mistral 5 Nano over Tailscale (1048576 ctx)

Switching writes logs/provider_state.json and updates shinka_task/.env plus
shinka_overnight.yaml. The running context proxy picks up the new profile on the
next request; the command also verifies/restarts the proxy when needed.
"""
from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict

TASK_DIR = Path(__file__).resolve().parent
if str(TASK_DIR) not in sys.path:
    sys.path.insert(0, str(TASK_DIR))

import provider_config as pc  # noqa: E402
import proxy_control  # noqa: E402


def check_endpoint(prof: Dict[str, Any]) -> Dict[str, Any]:
    base = (prof.get("base_url") or "").rstrip("/")
    if not base:
        return {"reachable": False, "detail": "no base_url configured"}
    key = pc.get_api_key(prof)
    try:
        req = urllib.request.Request(
            base + "/models",
            headers={"Authorization": f"Bearer {key}"},
        )
        with urllib.request.urlopen(req, timeout=6) as r:
            if r.status == 200:
                return {"reachable": True, "detail": f"GET /models -> 200 ({prof.get('model_id')})"}
            return {"reachable": False, "detail": f"GET /models -> {r.status}"}
    except Exception as exc:
        return {"reachable": False, "detail": f"{type(exc).__name__}: {str(exc)[:180]}"}


def print_profile(prof: Dict[str, Any], reach: Dict[str, Any]) -> None:
    print(f"Provider:       {prof['name']} — {prof.get('label')}")
    print(f"Model:          {prof.get('model_id')}")
    print(f"Upstream:       {prof.get('base_url') or '(unresolved)'}")
    print(f"Context window: {prof.get('context_window')} tokens"
          + (f" (loaded server reports {prof.get('server_context_window')})" if prof.get('server_context_window') else ""))
    print(f"Session rule:   {int(float(prof.get('session_utilization', 0.90)) * 100)}% of context = "
          f"{prof.get('session_budget')} tokens total (prompt+completion)")
    print(f"Prompt budget:  {prof.get('prompt_budget')} tokens "
          f"(reserve {prof.get('max_output_reserve')} output + {prof.get('template_overhead')} template)")
    timeout = prof.get("request_timeout")
    print(f"Request timeout: {'none (unlimited)' if timeout is None else str(timeout) + 's'}")
    print(f"Endpoint:       {'REACHABLE' if reach['reachable'] else 'UNREACHABLE'} — {reach['detail']}")
    sess = pc.load_session_state(prof["name"])
    if sess:
        print(f"Session:        #{sess.get('session_id', 1)} requests={sess.get('requests', 0)} "
              f"compactions={sess.get('compactions', 0)} "
              f"last_original={sess.get('last_original_tokens', 0)} last_prompt={sess.get('last_prompt_tokens', 0)}")
        if sess.get("last_handover_path"):
            print(f"Last handover:  {sess.get('last_handover_path')}")


def update_yaml(prof: Dict[str, Any]) -> None:
    yaml_path = TASK_DIR / "shinka_overnight.yaml"
    if not yaml_path.exists():
        return
    try:
        import yaml
    except Exception:
        return
    try:
        data = yaml.safe_load(yaml_path.read_text())
        if not isinstance(data, dict):
            return
        evo = data.setdefault("evo_config", {})
        spec = pc.active_model_spec(prof)
        evo["llm_models"] = [spec]
        evo["meta_llm_models"] = [spec]
        evo["novelty_llm_models"] = [spec]
        evo["embedding_model"] = pc.EMBED_MODEL_SPEC
        tmp = yaml_path.with_name(f".{yaml_path.name}.tmp.{os.getpid()}")
        tmp.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
        os.chmod(tmp, 0o644)
        os.replace(tmp, yaml_path)
    except Exception as exc:
        print(f"warning: could not update {yaml_path.name}: {exc}", file=sys.stderr)


def do_switch(name: str, strict: bool = False) -> int:
    name = name.strip().lower()
    if name not in pc.DEFAULT_PROFILES:
        print(f"unknown provider {name!r}; choose: unsloth, nano", file=sys.stderr)
        return 2
    prof = pc.resolve_profile(name)
    if name == "nano" and not prof.get("base_url"):
        print("ERROR: no Nano base_url; set ~/.config/opencode colab-mistral baseURL or SHINKA_NANO_BASE_URL", file=sys.stderr)
        return 2
    state = pc.write_provider_state(name)
    spec = pc.active_model_spec(prof)
    pc.update_dotenv(
        {
            "SHINKA_PROVIDER": name,
            "SHINKA_CONTEXT_MAX_TOKENS": str(prof["context_window"]),
            "SHINKA_SESSION_UTILIZATION": str(prof["session_utilization"]),
            "SHINKA_CONTEXT_MAX_TOKENS_SESSION_BUDGET": str(prof["session_budget"]),
            "SHINKA_ACTIVE_MODEL_ID": prof["model_id"],
            "SHINKA_ACTIVE_MODEL_SPEC": spec,
            "SHINKA_ACTIVE_BASE_URL": prof.get("base_url") or "",
            "LOCAL_LLM_SHIM_URL": pc.PROXY_URL,
            # Local Unsloth prefill/decode can be very slow; use effectively no timeout.
            "SHINKA_LLM_TIMEOUT": "604800",
            "SHINKA_LLM_BACKOFF_MAX_TIME": "604800",
            "SHINKA_LLM_BACKOFF_MAX_TRIES": "3",
            "SHINKA_LLM_BACKOFF_MAX_VALUE": "5",
            "SHINKA_LLM_MAX_RETRIES": "1",
        }
    )
    update_yaml(prof)
    reach = check_endpoint(prof)
    print(f"Switched Shinka LLM provider -> {name} ({state.get('label')})")
    print_profile(prof, reach)
    if not reach["reachable"]:
        print("WARNING: endpoint is currently unreachable; Shinka will fail until it is available.", file=sys.stderr)
        if name == "nano":
            print("         Start/recover the Colab G4 runtime; the proxy follows OpenCode's colab-mistral baseURL automatically.", file=sys.stderr)
    try:
        h = proxy_control.ensure_proxy()
        print(f"Proxy:          ready {pc.PROXY_URL} policy={h.get('policy_version')} provider={h.get('provider')}")
    except Exception as exc:
        print(f"WARNING: proxy not ready: {exc}", file=sys.stderr)
        if strict:
            return 1
    if strict and not reach["reachable"]:
        return 1
    return 0


def do_status() -> int:
    prof = pc.resolve_profile()
    reach = check_endpoint(prof)
    print_profile(prof, reach)
    health = proxy_control.proxy_health()
    if health:
        print(f"Proxy:          running policy={health.get('policy_version')} provider={health.get('provider')} "
              f"session=#{health.get('session', {}).get('session_id')}")
    else:
        print("Proxy:          not running (will be started by shinka_switch or autopilot)")
    print("Switch with:    ./shinka_switch unsloth | ./shinka_switch nano")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Switch ShinkaEvolve between Unsloth local and Colab G4 Nano")
    ap.add_argument("command", nargs="?", default="status",
                    help="status | unsloth | nano")
    ap.add_argument("--strict", action="store_true", help="return nonzero if endpoint/proxy unreachable")
    args = ap.parse_args()
    cmd = args.command.strip().lower()
    if cmd in ("status", "show"):
        return do_status()
    if cmd in ("unsloth", "local", "option2"):
        return do_switch("unsloth", strict=args.strict)
    if cmd in ("nano", "g4", "colab", "option1"):
        return do_switch("nano", strict=args.strict)
    print("usage: shinka_switch [status|unsloth|nano]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
