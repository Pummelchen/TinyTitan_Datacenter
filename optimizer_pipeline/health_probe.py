#!/usr/bin/env python3
"""Fresh-config endpoint health probe used by run_optimizer.sh."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import llm_config


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("backend", choices=["colab", "local"])
    ap.add_argument("--timeout", type=float, default=6.0)
    args = ap.parse_args()
    ok, msg = llm_config.probe_backend(args.backend, timeout=args.timeout)
    print(f"{args.backend}: {'OK' if ok else 'DOWN'} - {msg}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
