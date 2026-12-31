#!/usr/bin/env python3
"""macOS thermal guardrails for benchmark/evaluation runs."""
from __future__ import annotations

import re
import subprocess
import time
from typing import Tuple


def thermal_status() -> Tuple[str, str]:
    """Return (level, raw) where level is nominal|warning|serious|critical."""
    try:
        p = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10)
        raw = ((p.stdout or "") + (p.stderr or "")).strip()
    except Exception as exc:
        return "nominal", f"pmset unavailable: {exc}"
    low = raw.lower()
    if "critical" in low:
        return "critical", raw
    if "serious" in low or re.search(r"thermal warning level\s*=\s*[1-9]", low):
        return "serious", raw
    # CPU_Speed_Limit below 80 usually indicates throttling pressure.
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", raw)
    if m and int(m.group(1)) < 80:
        return "serious" if int(m.group(1)) < 60 else "warning", raw
    return "nominal", raw


def wait_for_thermal_ok(*, poll_seconds: int = 15, max_wait_seconds: int = 1800, log=None) -> None:
    """Pause until thermal pressure is nominal, or raise after max_wait."""
    deadline = time.time() + max(0, int(max_wait_seconds))
    while True:
        level, raw = thermal_status()
        if level in ("nominal", "warning"):
            return
        if log:
            log(f"thermal pressure {level}; pausing evaluation for {poll_seconds}s ({raw[:160]})")
        if time.time() >= deadline:
            raise RuntimeError(f"thermal pressure remained {level} after {max_wait_seconds}s: {raw[:200]}")
        time.sleep(max(1, int(poll_seconds)))
