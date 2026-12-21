#!/bin/zsh
# Build the 27 fixed-row vision MLP CoreML/ANE models and their manifest.
#
# Usage: tools/build_vision_ane_mlp.sh <vision_weights.safetensors> <output-dir>
#
# Run this on the conversion Mac (coremltools + Xcode). The default Python is
# .runtime/tooling-venv/bin/python or ~/ttdd-convert-venv/bin/python3; override with PYTHON=...
set -e
SIDECAR="${1:?usage: build_vision_ane_mlp.sh <sidecar> <output-dir>}"
OUTPUT="${2:?usage: build_vision_ane_mlp.sh <sidecar> <output-dir>}"
if [[ ! -f $SIDECAR ]]; then
  echo "sidecar not found: $SIDECAR" >&2
  exit 1
fi
if [[ -z ${PYTHON:-} ]]; then
  if [[ -x .runtime/tooling-venv/bin/python ]]; then
    PYTHON=".runtime/tooling-venv/bin/python"
  elif [[ -x "$HOME/ttdd-convert-venv/bin/python3" ]]; then
    PYTHON="$HOME/ttdd-convert-venv/bin/python3"
  else
    PYTHON="python3"
  fi
fi
if ! command -v "$PYTHON" >/dev/null 2>&1 && [[ ! -x $PYTHON ]]; then
  echo "Python with coremltools not found at $PYTHON; set PYTHON=..." >&2
  exit 1
fi
mkdir -p "$OUTPUT/packages"
for layer in {0..26}; do
  package="$OUTPUT/packages/layer_$layer.mlpackage"
  if [[ -e $package || -e $OUTPUT/layer_$layer.mlmodelc ]]; then
    echo "output already exists for layer $layer in $OUTPUT" >&2
    exit 1
  fi
  "$PYTHON" tools/export_vision_ane_mlp.py "$SIDECAR" "$package" --layer "$layer" --rows 512
  xcrun coremlcompiler compile "$package" "$OUTPUT"
done
(
  cd "$OUTPUT"
  shasum -a 256 layer_*.mlmodelc/coremldata.bin > MANIFEST.sha256
)
echo "models: $OUTPUT (27 layers)"
