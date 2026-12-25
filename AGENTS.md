# TinyTitan Datacenter

TinyTitan Datacenter (**TTDD**) implements the clean-sheet Plan V3 proposal in `docs/redesign/2026-11-29-distributed-engine-design-v3.md` (superseding V1/V2). The previous implementation is preserved only as a reference under `legacy/pre-redesign/`. M0–M4 are complete under their recorded Phase A gates. Exact five-token reference parity (`[3709, 5513, 4961, 328, 248044]`) is verified on all four ranks. The ring transport is **raw L2 only** (`Sources/TB4NetC/TB4NetMessageChannel.c`: BPF, EtherType `0x88B5`, hardcoded NIC MACs; no TCP/UDP touches the ring; TCP is model download only), hardened with stall recovery (`7b828404`, 0 errors/retransmits/FEC) and a default 2,500 µs BPF receive-spin window (`62e00355`). Single-stream TP4 decode measures **11.31–11.37 tok/s** (paired candidate peak **11.38 tok/s**) on the 128-token Swift/C++ prompt at the safe **3,392-slot budget (4,070 dual-stride 544/816 KiB slots/node)** with zero new swap and exact output; **ticket-buffer sync** (`TTDD_TICKET_SYNC`) is **opt-in** on current `main` (`GPUSyncMode.fromEnvironment`, `Sources/MetalBackend/MetalContext.swift`); the measured default-on adoption (`99b971ec`, paired 9.78–9.81 tok/s on 512-token chapter generation) was reverted by `fa7fe46c`, and a 2026-12-10 paired A/B on the `39c298d5` cache-flush-fixed path measured it **slower in 4/4 pairs** (+2.24 to +7.16 ms/token), so it stays opt-in. **Prefill-only LZMESH is the default expert path** (`a7b6bcc8`): compressed PlanarZeroScatter + LZMESH during prefill and uncompressed planar during decode, resolving `~/Downloads/TTDD/lzmesh/rank<N>` and `~/Downloads/TTDD/lzmesh-raw/rank<N>`; `TTDD_EXPERT_LZMESH=0` opts out and `TTDD_LZMESH_PREFILL_ONLY=0` restores full-LZMESH decode. It measured −9.5% to −9.7% TTFT on the 512-token chapter prompt and −67/−71 ms prefill with −0.87/−3.76 ms/token decode in a clean 2026-12-11 paired re-test, with the frozen 5/5 gate exact on all four ranks. **Legacy Qwen/Nano MTP was dropped, while the Clean-Sheet TTDD Drafting Engine (MTP v2 on `NanoDistributedBackend`) and Zero-Swap 4-Session Continuous Batching (`continuous-four`) are implemented and physically qualified for Mistral 5 Nano (`docs/redesign/2026-12-25-nano-phase1-mtp-v2-phase2-four-session-results.md`):** MTP v2 fixes all six legacy MTP bottlenecks directly inside `NanoDistributedBackend` (zero-replay checkpointed `V = 2..4` causal verification, TP4-sharded `mtp_linear`, `expertSlab`-cached `mtp_experts.bin`, `24.5 MiB` in-place shortlist `lm_head`, and `O(1)`-rewind `≤1M` MTP `NanoSparseKVStore`), reaching `21.7–24.6 tok/s` peak on L1 hits (`12.69 tok/s` sustained, `100%` greedy & stochastic `min_p` parity, opt-in via `TTDD_NANO_MTP=1`), and its `batch2..4` BF16 trunk + deduplicated union MXFP4 kernels power `NanoSessionSlot[0..3]` 4-session continuous batching (`14.65 tok/s` short-ctx / `13.23–15.21 tok/s` `>2K` DCP aggregate at `D = 4`, `0` text swapouts, `100%` greedy & disconnect survivor parity). Read `docs/redesign/2026-12-25-nano-phase1-mtp-v2-phase2-four-session-results.md` and `docs/redesign/2026-12-11-main-state-reconciliation.md` first, then `docs/redesign/2026-12-11-post-lzmesh-experiments.md`, `docs/redesign/2026-12-09-host-kernel-ring-findings.md`, `docs/redesign/2026-12-09-lzmesh-prefill-only.md`, `docs/redesign/2026-12-08-decode-12tok-campaign.md`, and `docs/redesign/2026-12-02-current-status.md`.

## Naming

- **TT** means TinyTitan, the single-Mac sister project.
- **TTDD** means TinyTitan Datacenter, this repository.
- Use these exact abbreviations in new code, documentation, tasks, and discussions. Historical `ttd` references inside the archive are preserved, not current naming.

## Repository state

- **Toolchain & active production service (2026-12-25):** The root `Package.swift` uses **Swift tools 6.4.4**, Swift 6 language mode, complete strict concurrency, **macOS 27** (`macOS 27.3.1` / `Xcode 27.3` on the MacBook and all four Mac mini M2 nodes), strict C99 (`TB4NetC` and `TTDDMemoryBandwidth` with `-O2`), and warnings as errors. It builds `Core`, `Package`, `Mistral5Nano`, `Transport`, `TB4NetC`, `TB4Net`, `TB4NetSwiftC`, `TB4NetSwift`, `TTDDMemoryBandwidth`, `TTDDMonitorNative`, `MetalBackend`, `Packer`, `Runtime`, and executables `ttdd`, `ttdd-monitor` (**v73**), `ttdd-tb4-copy`, `ttdd-swift-l2`, and `ttdd-swift-saturation` with tests. **Mistral 5 Nano** (`95.2B-A6.7B`, `models/mistral5nano-fast` + `vision/vision_weights.safetensors`) is the active deployed production target across all four nodes (`http://100.121.201.101:8089/v1`, supervised by `com.pummelchen.tinytitan-watchdog`, emergency fallback `bin/ttdd-test` & `mistral-run/ttdd-test`) running the zero-swap Qwen-residency unified engine (`NanoDistributedBackend`) in default **4-session continuous batching (`continuous-four`, `D ∈ 1..4`; `--mistral-serving single-stream` explicit override)** with **1M (`1,048,576`-token) context**, universal **Three-Role Agent Architecture** system prompt (`Sources/CLI/TTDDSystemPrompt.swift`, pinned `2,048`-token cross-slot snapshot: `44.50 s` / `47.49 tok/s` cold super-prefill → `3.31 s` cross-prompt TTFT → `320.5 ms` sticky-slot warm TTFT), `13.75–14.19 tok/s` (`15.17 tok/s` peak) single-stream short-ctx / `10.12–11.39 tok/s` `>2K..15K` DCP decode, `14.65 tok/s` (`D = 4` short-ctx) / `13.23–15.21 tok/s` (`D = 4` `>2K` DCP) aggregate 4-session decode (`0` text swapouts), opt-in **MTP v2** drafting engine (`TTDD_NANO_MTP=1`, `21.7–24.6 tok/s` peak), unified `OpenAIURLService` API parity (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`), XGrammar token masking & logprobs, bare `NAME{json}` + `<tool_call>` recovery, 5-second SSE prefill keepalive + per-slot lockstep 4-rank disconnect cancellation, `[THINK]`/`[/THINK]` reasoning separation (`low`/`medium`/`high`/`max`/`xhigh`), Pixtral multimodal vision (images, PDF, video; `max |diff| = 1.5e-6`), and automatic per-node TB4 raw-L2 cable/peer discovery (`TB4NetCableDiscovery`, serialized `tinytitan-ring.sh`); see `docs/redesign/2026-12-25-nano-phase1-mtp-v2-phase2-four-session-results.md`, `docs/redesign/2026-12-22-unified-url-api-model-parity.md`, and `docs/redesign/2026-12-20-nano-qwen-engine-unification.md`. Qwen 3.8 Flash Next model weights have been removed from the four nodes to free SSD space while its full runtime, tests, and code remain intact in TTDD.
- **Qwen 3.8 Flash Next historical qualification baseline:** Physical execution includes exact reference parity, zero-swap qualification, checkpoint/resume, persistent OpenAI Chat/Responses and Anthropic Messages serving (`02e5771a`), and Metal I/O. The Qwen cache budget is **3,400 (4,080 dual-stride 544/816 KiB slots/node, 2,709.4 MiB)**; the qualified **11.31–11.37 tok/s** result was measured at the **3,392** budget (4,070 slots). Higher budgets (3,648 / 3,769) regressed or pushed rank 0 over the then-5,120 MiB cap with swap. The physical-footprint allowance is **5,222.4 MiB (5,476,083,302 bytes)** — the former 5,120 MiB plus the 102.4 MiB the bf16-promoted router, PLE-key, QSA-indexer, hyper-connection and GDN a/b groups cost (peak 4,396–5,088 MiB ≤ 5,222.4 MiB cap, zero swap, deterministic promoted frozen sequence `[3709, 27, 91, 316, 52933, 91, 29, 837, 198, 262, 364, 803]`; historical pure-Q8 frozen sequence `[3709, 5513, 4961, 328, 248044]`). With the `93dc1f0d` L1+L2 `mmap` expert cache hierarchy (`L1=3,140` [3,768 `MTLBuffer` slots] + `L2=760` `mmap` victim/staging slots in `ttdd serve`), short-context QSA `indexer_q` skip, and vectorized BF16 + fused Q8/BF16-tail Metal kernels (`docs/redesign/2026-12-13-promoted-bf16-speed-optimizations.md`), Qwen promoted-BF16 measured **5,295–5,484 ms prefill (5,371–5,552 ms TTFT)** and **10.37–10.73 tok/s decode** (up to **10.93–11.07 tok/s** at `L1=3,160 + L2=920`) on the canonical user prompt. Storage precision is a closed vocabulary at load and every inline-Q8 reader refuses a promoted record (`promotedRecordReadAsQ8`); see `docs/redesign/2026-12-12-promoted-bf16-weights.md`. The ring is raw L2 only (no UDP/TCP; BPF access via `chmod 666 /dev/bpf*` on the dedicated nodes). Sustained 32K ≥20 tok/s and remaining ANE prefill integration remain open (MTP is dropped). Qwen vision input (images, PDF, and video) was physically qualified **75/75** on the Metal (MPS) vision tower (GPU/CPU oracle max |diff| 1.08e-05, 372.9 MiB peak at the 1024-px PDF raster); see `docs/redesign/2026-12-08-media-input-qualification.md`.
- Keep new implementation within the user's authorized task scope. Model-dependent claims require the completed, verified source install and the corresponding real gate.
- TB4Net is the sole intended production transport. Its immutable upstream snapshot and provenance live in `Vendor/TB4Net/`; do not modify that vendored core. TTDD-specific message and ring adapters live in `Sources/TB4NetC/` and `Sources/TB4Net/`. Legacy TCP was removed after the replacement passed its correctness tests. Production traffic must use fail-closed Thunderbolt discovery, with no Wi-Fi/LAN/USB fallback.
- The MacBook is for source editing and conversion/packing. **`node1` is nominated for builds** (e.g., via `tools/build_m2_release.py` under `~/Downloads/TTDD`) because the MacBook is often too busy. **`TB4NetC` must always be compiled with `-O2`** (configured in `Package.swift` and verified by the release build receipt). Do not execute TT/TTDD test, inference, capture, or benchmark binaries on the MacBook; run them only on the nodes. Existing local evidence remains historical and must not be extended with new local runs.
- Device placement is unrestricted. GPU/Metal, Metal I/O, ANE, and CPU may be used for prefill or decode wherever they are fastest and correct. There is no per-stage placement requirement, placement policy, or owner-approval gate. Correctness, reference parity, determinism, memory, and zero-swap gates still apply to the chosen implementation.
- Every project path on a node must be contained under `~/Downloads/TTDD`.
- Nodes currently run GUI-less with autologin off. Verify console, full ring, fan, Tailscale, Wi-Fi/default route, memory, and existing processes before any distributed run; never start a degraded three-node workload. Local recovery runbooks `boot_nodes.txt` and `gui_less_nodes_prompt.txt` are intentionally gitignored because they contain private addresses.
- `legacy/pre-redesign/` is a complete snapshot of the former repository layout. Its historical instructions, manifests, tests, tools, benchmarks, and documents remain in their original relative locations.
- Do not add features, optimizations, or routine maintenance to the legacy implementation. Consult it for measurements, design lessons, protocol details, and prior art only.
- Run historical code only when a task explicitly requires a reference experiment. Run it from `legacy/pre-redesign/` and follow `legacy/pre-redesign/AGENTS.md`; model-dependent checks still require already installed models.
- New design work belongs in `docs/redesign/`. Proposed behavior must not be presented as implemented; implemented contracts must not be presented as architecture approval or model correctness evidence.

## Emergency fallback ttdd-test (explicit promotion only)

`bin/ttdd-test` and `mistral-run/ttdd-test` on `node1`–`node4` are the preserved known-good emergency fallback binaries. **Never promote, overwrite, or replace `ttdd-test` automatically** as part of a build, release, deployment, verification, or agent workflow. Only promote or replace `ttdd-test` when the user explicitly instructs it; otherwise the fallback could become a copy of the very broken build it exists to rescue.

Normal `ttdd` deployments must update only `ttdd` (and its build receipt) and leave `bin/ttdd-test`, `mistral-run/ttdd-test`, and their receipts untouched. To launch the emergency fallback manually on `node1`, run `~/Downloads/TTDD/start-ttdd-test.sh` (source: `start-ttdd-test.sh` in this repository); it pauses the production watchdog, stops the current ranks on all four nodes, starts `mistral-run/ttdd-test` on ranks 0–3, and checks `/v1/models`. Restore production only when the user asks.

## Node shutdown (explicit user request only)

To gracefully shut down all four nodes, use
[`tools/shutdown_nodes.sh`](tools/shutdown_nodes.sh). It is **never** run
automatically. The user must explicitly request a cluster shutdown; the script
additionally requires `--yes` and otherwise only prints the plan.

The script preflights SSH to node1-node4, stops the node1 cluster watchdog and
per-node serve agents so ranks do not relaunch, optionally drains an active
request with `--drain-seconds N`, TERMs/KILLs the ttdd serve processes, and
issues `shutdown -h now` to nodes 2-4 before node1. Do not invoke `--yes`
during normal development or testing.

## Client CLI testing

- OpenCode CLI checks against the cluster use the **system-installed CLI** — `opencode` on `PATH` (`/opt/homebrew/bin/opencode` → `/Applications/OpenCode.app/Contents/Resources/opencode-cli`) — never a repository-local or ad-hoc copy.
- Run it from a directory **outside** the repository. From inside the checkout OpenCode injects this `AGENTS.md` and repository context, and the canonical prompt is then read as a question about TTDD's own Swift/C++ code rather than as a general language question. Use `--archived` so the test sessions stay out of the session list.
- Procedure, measurements and limits: `docs/redesign/2026-12-12-opencode-cli-qualification.md`.

## Monitor build versioning

Every build that produces `ttdd-monitor` must advance `MonitorVersion.current`
before compiling. Use `tools/build_ttdd_monitor.sh`; it increments the `vNN`
build number, builds the release binary, and verifies the binary's `--version`
matches. Never deploy a monitor binary that still reports the previous `vNN`.
If a different build command rebuilds the monitor, bump `Version.swift` before
that build and verify the resulting version too. The rule exists because
monitor label/UI revisions were repeatedly shipped while the header still said
`v38`.

## Human-owned README

`README.md` is written and maintained by the human owner. No AI agent may change it, including its badges. If it becomes inconsistent with the repository state, report that and leave it untouched.

## Canonical user benchmark prompt

- `"difference swift vs c++ in detail in 10 chapters"` (exact string; use this prompt for user-prompt TTFT, prefill, and decode benchmarks).

## Related project

The single-Mac TinyTitan repository (**TT**) is a separate sister project. It may be studied for design lessons, but TTDD remains standalone unless a future approved design explicitly decides otherwise.

## Completion and publication

For implementation work: code, test, audit, document, and update the project tracker. Keep changes on `main`, commit and push completed major tasks, and synchronize the GitHub wiki after publishing. Do not create release tags or publish legacy release artifacts as part of redesign work.
