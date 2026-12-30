#!/usr/bin/env bash
# Standalone node1 prototype build/run (never run on the MacBook). No production processes are touched.
set -euo pipefail
PROTO="${PROTO:-/Users/node1/Downloads/TTDD/mxfp4_tile_proto}"
MODELS="${MODELS:-/Users/node1/Downloads/TTDD/models/mistral5nano-v2/node1}"
SRC="${SRC:-/Users/node1/Downloads/TTDD/src-v2}"
cd "$PROTO"

python3 convert_mxfp4_tile.py \
  --manifest "$MODELS/manifest_v2.json" \
  --experts-file "$MODELS/experts_hot_v2.bin" \
  --out-dir "$PROTO/artifacts"

python3 extract_baseline_shaders.py \
  --src-root "$SRC" \
  --out "$PROTO/baseline_shaders.metal"

swiftc -O main.swift -o mxfp4_tile_bench -framework Metal -framework Foundation
./mxfp4_tile_bench baseline_shaders.metal tile_shaders.metal artifacts run | tee results_node1.txt

clang -fobjc-arc -O2 -framework Metal -framework Foundation mtltensor_probe.m -o mtltensor_probe
./mtltensor_probe | tee mtltensor_probe.txt
