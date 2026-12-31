#!/usr/bin/env bash
# Atomically update optimizer_pipeline/llm_backends.yaml colab.base_url and probe /models.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$ROOT_DIR/optimizer_pipeline/.venv/bin/python"
HEALTH_PROBE="$ROOT_DIR/optimizer_pipeline/health_probe.py"

usage() {
  echo "Usage: $0 <new-colab-base-url>" >&2
  echo "Example: $0 https://xyz.trycloudflare.com/v1" >&2
}

if [[ $# -ne 1 || -z "${1:-}" ]]; then
  usage
  exit 2
fi
NEW_URL="$1"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: missing Python venv at $PY" >&2
  exit 1
fi

if ! "$PY" - "$NEW_URL" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path("optimizer_pipeline").resolve()))
import llm_config
url = llm_config.normalize_base_url(sys.argv[1])
llm_config.update_backend_url("colab", url)
print(f"Updated backends.colab.base_url -> {url}")
PY
then
  echo "ERROR: failed to update colab base_url" >&2
  exit 1
fi

echo "Probing new Colab G4 endpoint (/models)..."
if "$PY" "$HEALTH_PROBE" colab --timeout 12; then
  echo "Colab G4 tunnel is LIVE and models endpoint responded."
  exit 0
fi
echo "WARNING: updated URL saved, but /models probe failed; daemon will hot-reload and retry automatically." >&2
exit 1
