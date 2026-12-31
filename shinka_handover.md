# TTDD Shinka Handover — Operational Facts

## Section 0 — LLM provider switch & context policy (2026-12-31)

- **Simple switch:** `./shinka_switch status`, `./shinka_switch unsloth`, `./shinka_switch nano` (aliases `local`/`option2` and `g4`/`colab`/`option1`).
- **Option 2 (unsloth):** local Unsloth Studio `http://127.0.0.1:8888/v1`, model `dendriteholdings/Ingot-VIII-35B` (4-bit Qwen4 35B A3B; only quantization differs from upstream), **131072-token** loaded context (verified from `/v1/models` `context_length`). Hard session rule: **90% of 131072 = 117964 tokens total** (prompt + completion). Prompt budget is 112844 tokens for 4096-output calls and 108748 for 8192-output repair calls; exact `/tokenize` is used at `http://127.0.0.1:8888/tokenize` (verified; `/v1/tokenize` returns 405). Unsloth `Message too long` (e.g. 132143 > 131072) must never reach Shinka. **No client-side generation timeout:** proxy `request_timeout=None` for unsloth, tokenize/embeddings also unbounded, and Shinka `SHINKA_LLM_TIMEOUT`/backoff are 604800 s so slow local prefill/completion cannot trigger retries/timeouts.
- **Option 1 (nano):** Colab G4 Mistral 5 Nano over Tailscale. The proxy reads the current OpenCode `colab-mistral` baseURL from `~/.config/opencode/opencode.jsonc` (typically `http://<colab-tailscale-ip>:8001/v1`, model `mistral-nano`), so it follows Tailscale IP changes after G4 recovery. Gateway key is read from `~/.config/opencode/mistral-gateway-key`; never stored in `.env` or logs. Context 1048576 → 90% session budget = 943718 tokens.
- **Context-safe proxy:** `shinka_task/context_proxy.py` listens on `http://127.0.0.1:8899/v1` (policy `shinka-context-policy-v1`). It auto-compacts oversized genome prompts by rotating complete files under the session budget, writes a compact omitted-file index, tracks per-provider sessions in `shinka_task/logs/sessions/`, and on true context overflow writes a proper handover (`<provider>-session-<N>-handover.md` / `-latest-handover.md`), starts a new logical session, retries with a tighter budget, and never lets a context-too-long 400 escape to Shinka. `/health` reports provider, model, context window, 90% session budget, prompt budget and session id.
- **State/config:** `shinka_switch` writes `shinka_task/logs/provider_state.json`, updates `shinka_task/.env` (`SHINKA_PROVIDER`, `SHINKA_CONTEXT_MAX_TOKENS`, `SHINKA_SESSION_UTILIZATION`, active model/base URL) and `shinka_task/shinka_overnight.yaml`; the running proxy picks up switches on the next request. Embeddings stay on local Unsloth Studio `http://127.0.0.1:8888/v1` (`bge-small-en-v1.5`) and require Unsloth Studio running. Autopilot and `evaluate.py` repair/summary calls route through the proxy and verify the active provider before launching.

## Section 1 — Build & Packaging Mechanics

- Repository path (MacBook): `/Users/andreborchert/Downloads/TinyTitan_Datacenter`; git branch at handover: `shinka-baseline`, HEAD `fdf88233` (parent `4308baa3`).
- Node1 build mirror: `/Users/node1/Downloads/TTDD/src-v2/` (full Swift package tree; edits are synced from MacBook before building).
- Toolchain: Swift 6.4.4, macOS 27.3.1 (`arm64`), `xcodebuild`/Xcode 27.3 (`/Applications/Xcode.app/Contents/Developer/usr/bin/xctest`), native Apple M2 (`target-cpu apple-m2`).
- `TB4NetC` C sources always compiled with `-O2 -mcpu=apple-m2 -Werror`; Swift with `-O -target-cpu apple-m2 -warnings-as-errors`; CXX with `-O2 -mcpu=apple-m2 -warnings-as-errors` (see `Package.swift`, `tools/build_m2_release.py`).
- Release executable build (verified on node1; 194 s cold LTO):
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift build -c release \
    -Xswiftc -O -Xswiftc -target-cpu -Xswiftc apple-m2 \
    -Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2'
  ```
- Release test-bundle build (verified on node1; ~35–63 s incremental):
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift build -c release --build-tests \
    -Xswiftc -O -Xswiftc -enable-testing -Xswiftc -target-cpu -Xswiftc apple-m2 \
    -Xcc -O2 -Xcc -mcpu=apple-m2 -Xcxx -O2 -Xcxx -mcpu=apple-m2'
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && for h in node2 node3 node4; do \
    rsync -az --delete .build/out/Products/Release/TTDDv3Tests.xctest/ \
    $h:~/Downloads/TTDD/src-v2/.build/out/Products/Release/TTDDv3Tests.xctest/; done'
  ```
- Built product locations on every node:
  - `~/Downloads/TTDD/src-v2/.build/out/Products/Release/TTDDv3Tests.xctest/Contents/MacOS/TTDDv3Tests` (28,454,104 B at handover build)
  - `~/Downloads/TTDD/src-v2/.build/out/Products/Release/ttdd`
  - `~/Downloads/TTDD/src-v2/.build/out/Products/Release/ttdd-pack-v3`
  - Production binaries (not rebuilt by the V3 test commands): `~/Downloads/TTDD/bin/ttdd`, `~/Downloads/TTDD/mistral-run/ttdd`; emergency fallback `/bin/ttdd-test` and `mistral-run/ttdd-test` preserved untouched.
- Standard exact-all-MXFP4 4-rank V3 environment (used by probe runs):
  `TTDD_V2_RANK=0..3 TTDD_V2_SKIP_SHA256=1 TTDD_V3_ALL_MXFP4=1 TTDD_V3_BLOCK_WAIT=1 TTDD_V3_SLOT_FLAG_SYNC=1 TTDD_V3_RING_FLAG_SYNC=1 TTDD_V3_CPU_WIDE=1 TTDD_V3_CPU_SHORTCUT=1 TTDD_V3_SPLIT_MOE=1`.
- Hardware-gate tests additionally require `TTDD_V2_HARDWARE=1`; probe gates use `TTDD_V3_PROBE=1` / `TTDD_V3_PROBE_DISTINCT=1` / `TTDD_V3_TREE_PROBE=1`; quality gate uses `TTDD_V3_QUALITY_GATE=1`.
- Optional env switches introduced/verified in working tree: `TTDD_V3_CPU_SHORTCUT_FAST=1`, `TTDD_V3_T2_EXCLUSIVE=1`, `TTDD_V3_PREFETCH_QOS=utility`, `TTDD_V3_T1_HOT_TO_MAIN=1`, `TTDD_V3_PREFETCH_QOS=background`, `TTDD_V3_CPU_SHORTCUT_TASKS=N`, `TTDD_V3_T2_EXTRA_SLOTS=N`, `TTDD_V3_ASYNC_PUMP=1`, `TTDD_V3_EXEC_WORKER=1`, `TTDD_V3_RING_REALTIME=1`, `TTDD_V3_GPU_PROFILE=1`, `TTDD_V2_K0_PROFILE=1`, `TTDD_V2_RING_TRACE=1` (+ `TTDD_V2_RING_TRACE_SKIP=N`).
- Release receipt tool `tools/build_m2_release.py` requires clean git tree on branch `main`, Swift 6.4.4, swiftlint; it writes `bin/ttdd` and `bin/ttdd.build-receipt.json`. Not run at handover (branch is `shinka-baseline`).

## Section 2 — 4x Mac mini M2 Cluster Topology & Execution

- SSH config aliases (`~/.ssh/config`, key `~/.ssh/id_ed25519`, `BatchMode=yes` works):
  | Rank | Alias | Hostname | Tailscale IP | SSH user | Wi-Fi `en1` | TB `en2` | TB `en3` | lo0 alias |
  |---:|---|---|---|---|---|---|---|---|
  | 0 | `node1` | Node1 | `100.121.201.101` | `node1` | `10.43.1.103` | `10.44.12.1` | `10.44.41.1` | `10.44.0.1` |
  | 1 | `node2` | Node2.local | `100.77.238.113` | `node2` | `10.43.1.178` | `10.44.12.2` | `10.44.23.1` | `10.44.0.2` |
  | 2 | `node3` | Node3.local | `100.98.189.37` | `node3` | `10.43.0.41` | `10.44.23.2` | `10.44.34.1` | `10.44.0.3` |
  | 3 | `node4` | Node4.local | `100.116.130.45` | `node4` | `10.43.0.129` | `10.44.41.2` | `10.44.34.2` | `10.44.0.4` |
- Thunderbolt raw-L2 ring links: physical interfaces `en2`/`en3`, MTU 65500, `/30` subnets:
  `node1 en2 10.44.12.1 ↔ node2 en2 10.44.12.2`; `node2 en3 10.44.23.1 ↔ node3 en2 10.44.23.2`; `node3 en3 10.44.34.1 ↔ node4 en3 10.44.34.2`; `node4 en2 10.44.41.2 ↔ node1 en3 10.44.41.1`.
  Raw L2 path uses `/dev/bpf*` (`crw-rw-rw-`, mode 666), EtherType `0x88B5`, BPF MAC filter, no TCP/UDP; `V2DistributedModelRunner.defaultRingNextLocalPort = 44560`, `defaultRingPrevLocalPort = 44561`; discovery via `TB4CableDiscovery`/`TB4NetCableDiscovery`. `networksetup` reports a Thunderbolt Bridge (`bridge0`) service on node3 only; node4 also has `en6`/`en7` 169.254.x.x active interfaces. No `~/Downloads/TTDD/tinytitan-ring.sh` exists on any node.
- SSH management traffic runs over Tailscale `utun0` addresses above (Wi-Fi is also active). All project paths on nodes are under `~/Downloads/TTDD`.
- Models on each node:
  - Packed V3/V2 artifact root: `~/Downloads/TTDD/models/mistral5nano-v2/node<rank+1>/` (11 GB/node): `trunk_v2.bin` 1.2G, `experts_hot_v2.bin` 1.8G, `experts_tail_v2.bin` 7.4G, `mtp_experts_v2.bin` 272M, `embed_v2.bin` 204M, `embed_top16k_q8.bin` 51M, `codebooks4d_v2.bin` 232K, `manifest_v2.json` 751K.
  - Source package root: `~/Downloads/TTDD/models/mistral5nano-fast/node<rank+1>/` (15 GB/node): `experts.bin` 11G, `trunk.bin`, `mtp_experts.bin`, `manifest.json`; exact all-MXFP4 mode reads `models/mistral5nano-fast/node<rank+1>/experts.bin`. Root also has `cluster.json`, `metadata/`, `vision/`.
- Runtime/cache files: `~/Downloads/TTDD/run/v3-kv-rank<rank>/v3-kv-pages.bin` (Tier-3 KV disk page file, 272 MB logical sparse/rank); `~/Downloads/TTDD/run/ttdd-cache/cache.sqlite` (shared `TTDDCacheStore`, prefix snapshots/tries/expert hotness).
- Launch command pattern for 4-rank V3 probe (all four ranks must run concurrently with identical test/env):
  ```bash
  for r in 0 1 2 3; do h=node$((r+1)); ssh -o BatchMode=yes $h "cd ~/Downloads/TTDD/src-v2 && env \
    TTDD_V2_RANK=$r TTDD_V3_PROBE=1 TTDD_V2_SKIP_SHA256=1 TTDD_V3_ALL_MXFP4=1 \
    TTDD_V3_BLOCK_WAIT=1 TTDD_V3_SLOT_FLAG_SYNC=1 TTDD_V3_RING_FLAG_SYNC=1 \
    TTDD_V3_CPU_WIDE=1 TTDD_V3_CPU_SHORTCUT=1 TTDD_V3_SPLIT_MOE=1 \
    TTDD_V3_CPU_SHORTCUT_FAST=1 TTDD_V3_T2_EXCLUSIVE=1 TTDD_V3_PREFETCH_QOS=utility \
    TTDD_V3_PROBE_WARMUP=8 TTDD_V3_PROBE_S1_STEPS=16 TTDD_V3_PROBE_S4_STEPS=8 \
    timeout 300 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest \
    -XCTest TTDDv3Tests.V3PerformanceProbeTests/testV3K0SingleAndFourSessionProbe \
    .build/out/Products/Release/TTDDv3Tests.xctest > /tmp/v3_probe_rank$r.log 2>&1" & done; wait
  ```
  (`run_probe_x.sh` in `/private/var/folders/gd/71hcflq91rj3skfxfh5ldccc0000gn/T/opencode/` implements this pattern for probe/distinct/tree/quality runs.)
- Production launcher `~/Downloads/TTDD/start-ttdd.sh` targets the production Qwen/Mistral-Nano `ttdd serve` service; no `ttdd serve` process is running at handover (`ttdd-watchdog.sh` on node1 and `ttdd-monitor --agent --rank 1/2/3` on nodes 2–4 remain running from prior production setup).
- Exact cleanup sequence for orphaned remote benchmark workers (run after any crash/timeout):
  ```bash
  for h in node1 node2 node3 node4; do
    ssh -o BatchMode=yes $h 'pkill -TERM -f "TTDDv3Tests\.xctest" 2>/dev/null || true; \
      pkill -TERM -f "timeout 300 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest" 2>/dev/null || true; \
      pkill -TERM -f "swift-build" 2>/dev/null || true'
  done
  sleep 2
  for h in node1 node2 node3 node4; do
    ssh -o BatchMode=yes $h 'pkill -KILL -f "TTDDv3Tests\.xctest" 2>/dev/null || true; \
      pkill -KILL -f "timeout 300 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest" 2>/dev/null || true; \
      pkill -KILL -f "swift-build" 2>/dev/null || true; \
      pgrep -fl "xctest|ttdd serve|ttdd-test serve|swift-build" || true'
  done
  ```

## Section 3 — Mutable Engine Boundary vs. Black-Box Invocation

- Compiled V3 engine target (`Package.swift` target `TTDDv3`, path `V3/Sources/TTDDv3/`): all `.swift` files there, including `V2DistributedModelRunner.swift`, `V2MacroBlockExecutor.swift`, `V2MemoryArena.swift`, `V2ArtifactLoader.swift`, `V2S3FIFOExpertCache.swift`, `V2LookaheadStreamer.swift`, `V2NVMeReader.swift`, `V2RadixCoWStatePool.swift`, `V2PrefixDiskCache.swift`, `V2PolledRingEngine.swift`, `V2SequentialPrefill.swift`, `V2AdaptiveWaveEngine.swift`, `V2TreeMTPExecutionEngine.swift`, `V2OpenAIServingAdapter.swift`, `V2Formats.swift`, `V2Codecs.swift`.
- Other compiled sources linked into `TTDDv3`/tests:
  - `Sources/TB4NetC/TB4NetMessageChannel.c`, `Sources/TB4NetC/TTDDCPUQ8.c`, `Sources/TB4NetC/include/TB4NetMessageChannel.h` (raw-L2 ring and CPU NEON/Q8 helpers).
  - `Sources/MetalBackendV2/*.swift` (Metal shader sources/kernels incl. `BimodalLatentMoEShaders.swift`, `Q8G32LinearShaders.swift`, `TreeGDPAndSparseMQAShaders.swift`).
  - `Sources/Mistral5Nano/`, `Sources/Core/` (`TTDDCacheStore.swift`, `TTDDExpertHotness.swift`), `Sources/Package/`, `Sources/MetalBackend/`, `Sources/Transport/`, `Sources/TB4Net/`, `Sources/TTDDMemoryBandwidth/`, `Sources/Runtime/`.
  - Packer executable target `TTDDv3Packer` (`V3/Sources/TTDDv3Packer/`, product `ttdd-pack-v3`).
- Non-compiled/reference/immutable boundaries: `Vendor/TB4Net/` (immutable vendored core; do not modify), `V3/V1/`, `V3/V2/`, `V3/docs/`, `V3/tools/`, `legacy/pre-redesign/` (not compiled by root `Package.swift`), `README.md` (human-owned; do not modify). Tests target `TTDDv3Tests` is `V3/Tests/TTDDv3Tests/`. Production `CLI` target imports `TTDDv2`/`TTDDv3` separately; `ttdd serve --engine mistral-v2` invokes `V2ServeCommand` from `Sources/TTDDv2`, not `V3/Sources/TTDDv3`.
- Black-box deterministic inference invocation (no server/stdin CLI for V3; XCTest is the contract):
  - Canonical prompt: `"difference swift vs c++ in detail in 10 chapters"`; tokenization `[1] + tokenizer.encode(prompt)` (12 tokens in S1; S4-distinct prompts token counts 12/12/11/11).
  - S1/S4-fork probe: `TTDDv3Tests.V3PerformanceProbeTests/testV3K0SingleAndFourSessionProbe`, env `TTDD_V3_PROBE=1`, `TTDD_V2_RANK=0..3`, standard exact env above. Output: `[V2-TRACE] {json}` lines on stdout; `{"task":"V3-PROBE-SEQ","seq":[...]}` (S1 then S4), and `{"task":"V3-PROBE","s1_step_ms":...,"s1_tok_s":...,"s4_step_ms":...,"s4_tok_s":...}`; XCTest returns exit 0 on pass, non-zero on assertion/crash. All four ranks must emit identical `seq` for deterministic greedy verification.
  - S4-distinct probe: `TTDDv3Tests.V3PerformanceProbeTests/testV3K0FourSessionDistinctPromptsProbe`, env `TTDD_V3_PROBE_DISTINCT=1`; output `{"task":"V3-PROBE-S4-DISTINCT","s4_step_ms":...,"s4_tok_s":...,"seqs_head":[...]}`.
  - Tree-MTP single-session probe: `TTDDv3Tests.V3PerformanceProbeTests/testV3TreeMTPSingleSessionProbe`, env `TTDD_V3_TREE_PROBE=1`, `TTDD_V3_TREE_PROBE_TOKENS`; output `{"task":"V3-TREE-PROBE",...}`.
  - 2,048-token quality gate: `TTDDv3Tests.V3QualityGateTests/testV3Holdout2048QualityGate`, env `TTDD_V3_QUALITY_GATE=1`; threshold log fields `holdout_tokens`, `ppl_delta_pct`, `greedy_agreement_pct`, `swapouts_delta`, `passed` (documented reference: `ppl_delta_pct=0`, `greedy_agreement_pct=100`, `swapouts_delta=0`).
  - 512-token Tree-MTP vs K0 greedy parity: `TTDDv3Tests.V2TreeRejectionSamplerTests/testHardwareFourRank512TokenRealModelGreedyParityGate`, env `TTDD_V2_HARDWARE=1`; emits `{"task":"V2-M4.3","greedy_tokens":512,"greedy_parity":true,...}`.
  - CPU shortcut kernel parity: `TTDDv3Tests.V3CPUShortcutParityTests` (node1-only, prints `V3-CPU-SHORTCUT M=1/2/4 ...`).
- Packer CLI: `ttdd-pack-v3 --mode repack-v2-variant --source-model models/mistral5nano-fast --input-v2 models/mistral5nano-v2 --out models/mistral5nano-v3g --variant G|E --rank R [--verify-slices]` (from `V3/Sources/TTDDv3Packer`).

## Section 4 — Latest Verified Baseline Telemetry

All measurements on 4 nodes (`node1`–`node4`) with release test bundle built from `shinka-baseline` HEAD `fdf88233`, unless noted.

- Full working-build probe, env = standard exact env + `TTDD_V3_CPU_SHORTCUT_FAST=1 TTDD_V3_T2_EXCLUSIVE=1 TTDD_V3_PREFETCH_QOS=utility TTDD_V3_PROBE_WARMUP=8 TTDD_V3_PROBE_S1_STEPS=16 TTDD_V3_PROBE_S4_STEPS=8` (all four ranks identical):
  - S1: **64.84 ms/step, 15.42 tok/s** (`V3-PROBE`).
  - S4 fork/shared route: **87.70 ms/step, 45.61 tok/s aggregate** (`V3-PROBE`).
  - Peak process RSS sampled every 50 ms during run: node1 **5,234,768 KB**, node2 **5,233,728 KB**, node3 **5,232,416 KB**, node4 **5,236,112 KB**.
  - Swapouts during this run: 0 delta (counters stayed node1 2,188,851; node2 173,588; node3 178,680; node4 177,900).
- Short sanity probe (`TTDD_V3_PROBE_WARMUP=8, S1_STEPS=2, S4_STEPS=1`, same fast env): S1 **69.84 ms, 14.32 tok/s**, S4 **81.99 ms, 48.79 tok/s aggregate**; `V3-PROBE-SEQ` on ranks 0–3 identical: S1 `[1274,1633]`, S4 `[1274]`.
- Isolation/floor measurements (same build; env = fast+exclusive+utility unless stated):
  - Pre-ack events (`TTDD_V3_PREACK=1 TTDD_V3_STATIC_DESC=1 TTDD_V3_BYPASS_RESOLVE=1`): S1 **26.47–26.48 ms (37.77 tok/s)**, S4 **53.39–53.43 ms (74.87 tok/s aggregate)**.
  - Pre-ack with GPU shortcut (`TTDD_V3_CPU_SHORTCUT=0 TTDD_V2_SHORTCUT_GEMV=1`): S1 **29.79–29.82 ms (33.55 tok/s)**, S4 **57.75–57.79 ms (69.21 tok/s aggregate)**.
  - Compute-only (`TTDD_V3_COMPUTE_ONLY=1`, no ring/slot events): S1 **37.39–37.42 ms (26.74 tok/s)**, S4 **53.00–53.02 ms (75.45 tok/s aggregate)**.
  - Compute-only stage breakdown (M=1, `TTDD_V3_COMPUTE_BREAKDOWN=1`): full **38.07 ms**; attention **14.54 ms**; dense **1.39 ms**; shortcut **5.64 ms**; routed **5.62 ms**; shared **6.13 ms**; final/lm-head **2.44 ms**.
  - Mock ring no collective (`TTDD_V3_MOCK_RING=1 TTDD_V3_STATIC_DESC=1 TTDD_V3_BYPASS_RESOLVE=1`): S1 **33.45 ms (29.89 tok/s)**, S4 **51.22 ms (78.09 tok/s aggregate)**.
  - Static descriptors/bypass resolve real ring: S1 **49.28 ms (20.29 tok/s)**, S4 **81.95 ms (48.81 tok/s aggregate)**.
  - Derived deltas (real-cache run minus static-floor run): S1 **+15.56 ms**, S4 **+5.75 ms**; static-floor minus mock-ring: S1 **+15.83 ms**, S4 **+30.73 ms**.
- Profiled breakdown (K0_PROFILE, M=4, same fast env, `prof_best` run): `pump_us=75.69 ms`, `ring_collective_us=19.45 ms`, `ring_poll_own_us=41.45 ms`, `ring_cpu_wide_us=3.03 ms`, `slot_worker_resolve_us=11.25 ms`, `slot_cpu_shortcut_us=5.11 ms`, `tail_wait_us=5.19 ms`; cumulative cache counters at end: `t1_dynamic_hits=3976`, `t2_hits=268`, `nvme_misses=1796`, `prefetch_inserts=450`, `prefetch_t2_hits=268`, `prefetch_t2_evictions=257`.
- Prefill hardware gate (`V2SequentialPrefillTests/testHardwareFourRank2048TokenPrefillCachedTTFTAndDecodeITLGate`): not completed on current build. First attempt failed at startup with raw-L2 errors (`status=-3 count=98304 seq=1` ranks 0–2; `status=-4 count=36864 seq=1` rank3). Second attempt started at 01:06:38 UTC on all four ranks and was terminated during cleanup after running ~2 minutes without emitting `V2-M5.1`; no `cold_prefill_tok_s` / `cached_prefix_ttft_ms` / `decode_p99_itl_ms` values were produced. Probe prefill of the 12-token canonical prompt completes on all runs; measured prefill tok/s is not recorded in this handover.

## Section 5 — Confirmed Hardware/OS Crash & Swap Graveyard

- Node memory: `hw.memsize=8,589,934,592 B` (8 GiB), `hw.memsize_usable=8,065,368,064 B`; `iogpu.wired_limit_mb=4480`, `iogpu.wired_lwm_mb=4224`. Idle before load: free pages ~347k–355k (16 KiB pages), wired down ~89k–92k pages.
- V3 arena allocation (exact bytes): wired `MTLBuffer`s sum `4,227,891,200 B = 4,032.03125 MiB` (`trunkBuffer 1,335,885,824 B`, `expertArenaBuffer 2,398,748,672 B`, `stateAndKVBuffer 385,875,968 B`, `scratchRingBuffer 107,380,736 B`); POSIX unwired `822,083,584 B = 784.0 MiB` (`posixTier2Experts 668,467,200 B`, `posixTier2KV 100,139,008 B`, `posixTop16KEmbed 53,477,376 B`); total arena `5,049,974,784 B = 4,816.03125 MiB`.
- Peak process RSS measured on current build: ~`5,232,416–5,236,112 KB` (~`5,110–5,113 MiB`) per node; physical footprint gate documented as `≤5,040 MiB`.
- Confirmed swap history: prior documented baseline counters (2026-12-30 23:45 logs) node1 `2,160,355`, node2 `150,484`, node3 `153,572`, node4 `150,156`; counters at handover node1 `2,188,851`, node2 `173,588`, node3 `178,680`, node4 `177,900` (deltas `+28,496 / +23,104 / +25,108 / +27,744`). Runs executed in between included `TTDD_V3_T2_EXTRA_SLOTS=280` (+234 MiB POSIX), long `K0_PROFILE` runs, and prefill/quality gate attempts; exact run attribution was not isolated. `vm.swapusage` at idle handover: ~102–121 MiB used of 1024 MiB on each node. Documented prior result: adding `+600` Tier-2 HOBBIT slots (~0.5 GB) produced swapouts and slowed S4-distinct to 224 ms; `swapouts_delta == 0` is the required gate on all four nodes.
- CPU→GPU shared-memory spin deadlock: a Metal kernel spinning on a CPU-written `.storageModeShared` `atomic_uint` flag never observed the CPU store (standalone node1 probe `~/Downloads/TTDD/logs/gpu_probe/probe3.swift`: 200M atomic RMW iterations, flag unchanged until timeout; MTP `TTDD_V2_MTP_FLAG_SYNC`/`FLAG_WAIT` hung). CPU→GPU wake in V2/V3 uses `MTLSharedEvent`; GPU→CPU shared flag visibility works (`V3-GPU-FLAG`: seen before completion).
- Raw-L2 failure log: `TB4 raw-L2 AllReduce failed: status=-3 count=98304 seq=1` (WT_ERR_TIMEOUT) on ranks 0–2 and `status=-4 count=36864 seq=1` (WT_ERR_PROTOCOL) on rank3 during `V2SequentialPrefillTests/testHardwareFourRank2048TokenPrefillCachedTTFTAndDecodeITLGate` run at 01:06 UTC. Earlier `status=-3 count=36864 seq=3` occurred once during probe prefill on all ranks; immediate rerun of the same probe succeeded (`handover2`) on all four ranks with identical sequences. `status=-3` also occurred in `TTDD_V3_EXEC_WORKER=1 TTDD_V3_RING_REALTIME=1 TTDD_V3_STATIC_DESC=1 ...` run (`count=36864 seq=3`, SIGTRAP on ranks 0–3).
- `TB4 raw-L2 AllReduce failed: status=-3 count=98304 seq=1` (ranks 0–2) and `status=-4 count=36864 seq=1` (rank3) during the first hardware prefill gate attempt; second hardware prefill gate attempt was terminated by cleanup after ~2 minutes with no result emitted.
- `V2S3FIFOExpertCacheTests` run with default env (without exact-mode env) aborted with SIGTRAP (`Trace/BPT trap: 5`) after `test100KSimulatedEpochsZeroProtectedSlotCollisions` during `testConcurrentDuplicateColdInsertHasOneOwner` / `testEmptyCache...`; no error message captured before signal.
- `V2SequentialPrefillTests` unit tests fail under exact-mode env `TTDD_V3_ALL_MXFP4=1` with byte-size assertions (e.g., `1671168 != 1114112`, `427819008 != 285212672`) because tests expect non-exact HOBBIT byte strides while exact mode sets `hobbitSliceBytes=835,584`; hardware gate then runs.
- MTP flag-sync experimental paths (`TTDD_V2_MTP_FLAG_SYNC`, `TTDD_V2_MTP_FLAG_WAIT`, `TTDD_V2_MTP_FLAG_POLL`) are documented dead ends/hangs on this Metal driver; `TTDD_V2_RING_PARALLEL=1` regressed full probe to 882 ms S1.
