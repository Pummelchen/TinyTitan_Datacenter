# TTDD four-node microbenchmarks

These programs measure hardware behavior only. They are not an inference engine and do not read model weights. Results from the 2026-11-28 baseline are in `results/` and interpreted in `docs/redesign/2026-11-28-four-node-baseline.md`.

## Setup

All four nodes are administered over Tailscale with key-based SSH. `topology.json` records the administration addresses and direct Thunderbolt ring. Run all data-plane tests on the 10.44 addresses, not Tailscale.

Install `iperf3` for link throughput. The socket and SSD harnesses use only Python's standard library. The Metal harness uses the installed Swift 6.4 toolchain.

Copy the harnesses to each node:

```bash
scp benchmark/socket_bench.py benchmark/ssd_bench.py benchmark/metal_bandwidth.swift \
  nodeN@TAILSCALE_ADDRESS:Downloads/TTDD/benchmarks/
```

## Link throughput

Start one server on the destination's direct link address, then run the client from the source's direct address. Example for node1→node2:

```bash
ssh node2@100.97.158.87 'iperf3 -s -B 10.44.12.2 -p 5212'
ssh node1@100.66.125.48 \
  'iperf3 -c 10.44.12.2 -B 10.44.12.1 -p 5212 -t 10 -O 2 -J'
```

Repeat for links 2→3, 3→4, and 4→1 using `topology.json`. Stop only the servers started for the test. The accepted baseline used sequential, isolated, single-direction runs. A future loaded-ring result needs a synchronized start barrier and separately labeled reverse/bidirectional arms.

## Request/reply latency

Run one echo server and one client per link. Example for node1↔node2:

```bash
ssh node2@100.97.158.87 \
  'python3 Downloads/TTDD/benchmarks/socket_bench.py server --bind 10.44.12.2 --port 5412'
ssh node1@100.66.125.48 \
  'python3 Downloads/TTDD/benchmarks/socket_bench.py client --host 10.44.12.2 --bind 10.44.12.1 --port 5412'
```

The server exits after the client's clean close. Defaults cover 64 B through 1 MiB with 20 warm-ups and 200 measured exchanges per size.

## Cold expert-sized SSD reads

```bash
ssh nodeN@TAILSCALE_ADDRESS \
  'python3 Downloads/TTDD/benchmarks/ssd_bench.py --path Downloads/TTDD/benchmarks/ssd-nodeN.bin'
```

The harness creates an 8 GiB nonzero file, uses `F_NOCACHE`, reads 384 disjoint aligned 2,768,896-byte records per arm, and deletes the file in `finally`. It refuses to overwrite an existing file. `--keep` retains the fixture deliberately; delete only the fixture created by your own run. Do not use repeated offsets to report cold throughput.

## Metal bandwidth and submission

```bash
ssh nodeN@TAILSCALE_ADDRESS
swiftc -O Downloads/TTDD/benchmarks/metal_bandwidth.swift \
  -o Downloads/TTDD/benchmarks/metal-bandwidth \
  -framework Foundation -framework Metal
Downloads/TTDD/benchmarks/metal-bandwidth
```

The test allocates two 128 MiB buffers and performs no model inference. Remove the compiled benchmark binary when finished.

## Validation

```bash
python3 -m py_compile benchmark/socket_bench.py benchmark/ssd_bench.py
swiftc -O benchmark/metal_bandwidth.swift \
  -o benchmark/.build/metal-bandwidth -framework Foundation -framework Metal
python3 - <<'PY'
import json
from pathlib import Path
for path in Path('benchmark/results').glob('*.json'):
    json.loads(path.read_text())
print('all result files are valid JSON')
PY
```

Do not compare runs from different fixture sizes, cache policies, link paths, or concurrent-load conditions as though they were equivalent.

## CPU and RAM

```bash
swiftc -O benchmark/cpu_ram_bench.swift -o cpu_ram_bench \
  -framework Foundation -framework Accelerate
./cpu_ram_bench
```

Run three isolated rounds per node. The harness measures 256 MiB copies, a large vDSP dot product, and 1024³ SGEMM with deterministic checksums.

## Qualified ANE measurement

Generate the deterministic FP16 matrix model on a host with coremltools 9, copy the `.mlpackage` and `ane_bench.swift` to the node, then compile and run all paths beneath `~/Downloads/TTDD`:

```bash
python3 benchmark/generate_ane_model.py ane-matmul.mlpackage
xcrun coremlcompiler compile ane-matmul.mlpackage .
swiftc -O ane_bench.swift -o ane_bench -framework Foundation -framework CoreML
./ane_bench ane-matmul.mlmodelc 1024 4 500
```

Run three identical rounds. Accept ANE execution only when every operation reports `MLNeuralEngineComputeDevice` in `operation_devices`. Do not qualify from latency or zero/unsupported power telemetry alone. The accepted 2026-11-29 result includes three final rounds per node and the rejected FP32 fallback is excluded.

For current raw outputs, derived spreads, and full-duplex ring results, see `docs/redesign/2026-11-29-current-node-performance.md` and `benchmark/results/2026-11-29/`.
