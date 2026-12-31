#!/usr/bin/env python3
"""Relay daemon entry point: active V3 decode optimizer (K-Search <-> ShinkaEvolve)."""
from __future__ import annotations

import sys
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import v3_decode  # noqa: E402


def main() -> int:
    return int(v3_decode.main())


if __name__ == "__main__":
    raise SystemExit(main())
