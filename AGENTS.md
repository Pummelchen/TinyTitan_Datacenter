# TinyTitan Datacenter

TinyTitan Datacenter (**TTDD**) implements the clean-sheet Plan V3 proposal in `docs/redesign/2026-11-29-distributed-engine-design-v3.md` (superseding V1/V2). The previous implementation is preserved only as a reference under `legacy/pre-redesign/`. M0–M4 are complete under their recorded Phase A gates. Exact five-token parity is restored by `eba753fa`; the deployed hardened `b6c8f12b…` build (receipt `404faa53`) reproduces it on all four nodes. The current fixed-main K=0 ledger (`a65d519f`, 256-token prompt) measures **2.392 warmup-excluded decode tok/s**, 47/47 measured steps, **4,070 MiB/node** peak, zero swap, and identical 64-token outputs on all ranks; the earlier 2.789 tok/s / 3,391 MiB ledger is pre-fix history. Warm 256-token K=1 acceptance is **20/42 (47.6%)** with exact K=0 output. The matched 2,240-slot sweep measures K=0 at 2.273/2.386 tok/s, K=1 at 1.083 (20/42 accepted), K=2 at 1.055 (23/79), and K=3 at 0.912 (23/118), all with exact identical outputs and zero swap; K=0 is fastest. The intermittent source-loss START failure is root-caused and fixed (`2845feb2`), including a physical retry that completed with exact output. M5 remains active: MTP overhead optimization and useful acceleration, complete prefill integration, and sustained 32K ≥20 tok/s are open. Read `docs/redesign/2026-12-02-current-status.md` for the authoritative current state.

## Naming

- **TT** means TinyTitan, the single-Mac sister project.
- **TTDD** means TinyTitan Datacenter, this repository.
- Use these exact abbreviations in new code, documentation, tasks, and discussions. Historical `ttd` references inside the archive are preserved, not current naming.

## Repository state

- The root `Package.swift` uses Swift tools 6.4, Swift 6 language mode, macOS 26, and warnings as errors. It builds `Core`, `Package`, `Transport`, `TB4NetC`, `TB4Net`, `MetalBackend`, `Packer`, `Runtime`, and the `ttdd` CLI with tests. All four node base/overlay installations match their source hashes. Physical execution includes exact reference parity, zero-swap qualification, checkpoint/resume, persistent OpenAI serving, GPU MTP execution, and Metal I/O. The deployed node executable is `b6c8f12b4ef53a22bcc7bb6fec3dc763e9c7178ed5568d632f172e0d9cfecb74` (receipt `404faa53`); current `main` additionally contains the four-rank ANE artifact pipeline/index loader, prefill-only HC-MLP-up/router and shared-expert gate/up substitution, and ring-trace work. The 2026-12-04 hardened-binary cache A/B rejects 3,200 slots (all three deltas negative); 2,240 slots stays. Final current-main rebuild/attestation, useful MTP acceleration, remaining prefill integration, and sustained 32K ≥20 tok/s remain open.
- Keep new implementation within the user's authorized task scope. Model-dependent claims require the completed, verified source install and the corresponding real gate.
- TB4Net is the sole intended production transport. Its immutable upstream snapshot and provenance live in `Vendor/TB4Net/`; do not modify that vendored core. TTDD-specific message and ring adapters live in `Sources/TB4NetC/` and `Sources/TB4Net/`. Legacy TCP was removed after the replacement passed its correctness tests. Production traffic must use fail-closed Thunderbolt discovery, with no Wi-Fi/LAN/USB fallback.
- The MacBook is for source editing, conversion/packing, and building only. Do not execute TT/TTDD test, inference, capture, or benchmark binaries on it; run them only on the nodes. Existing local evidence remains historical and must not be extended with new local runs.
- Production inference and compute tests use GPU/Metal, Metal I/O, or ANE as appropriate. Restrict CPU tests to CPU-only manifest, protocol, transport, CLI, state, and tokenizer code. Prefill uses ANE for every non-exempt stage. The owner-approved Metal exemptions are exactly `hcAttnDown`/`hcMLPDown` inline-Q8 (`c9ef0455`); composed GDN QKV/Z/out; all six composed QSA projections; QSA score normalization/softmax, selection, and attention state; shared-expert DOWN; routed-expert DOWN; grouped RMSNorm; HC SiLU-scale; SwiGLU; routing softmax; GDN recurrence; and PLE-row state, as recorded in `docs/redesign/2026-12-04-ane-placement-decisions.md`. Qualified HC-up/router, shared-expert gate/up, and routed-expert gate/up remain on ANE; GDN A/B remain ANE-only pending composed gates. CPU compute, tolerance changes, blanket fallback, and decode/MTP ANE activation are forbidden. Every stage outside these exact exemptions must fail closed on missing or non-ANE placement. Decode remains on Metal.
- Every project path on a node must be contained under `~/Downloads/TTDD`.
- Nodes currently run GUI-less with autologin off. Verify console, full ring, fan, Tailscale, Wi-Fi/default route, memory, and existing processes before any distributed run; never start a degraded three-node workload. Local recovery runbooks `boot_nodes.txt` and `gui_less_nodes_prompt.txt` are intentionally gitignored because they contain private addresses.
- `legacy/pre-redesign/` is a complete snapshot of the former repository layout. Its historical instructions, manifests, tests, tools, benchmarks, and documents remain in their original relative locations.
- Do not add features, optimizations, or routine maintenance to the legacy implementation. Consult it for measurements, design lessons, protocol details, and prior art only.
- Run historical code only when a task explicitly requires a reference experiment. Run it from `legacy/pre-redesign/` and follow `legacy/pre-redesign/AGENTS.md`; model-dependent checks still require already installed models.
- New design work belongs in `docs/redesign/`. Proposed behavior must not be presented as implemented; implemented contracts must not be presented as architecture approval or model correctness evidence.

## Human-owned README

`README.md` is written and maintained by the human owner. No AI agent may change it, including its badges. If it becomes inconsistent with the repository state, report that and leave it untouched.

## Related project

The single-Mac TinyTitan repository (**TT**) is a separate sister project. It may be studied for design lessons, but TTDD remains standalone unless a future approved design explicitly decides otherwise.

## Completion and publication

For implementation work: code, test, audit, document, and update the project tracker. Keep changes on `main`, commit and push completed major tasks, and synchronize the GitHub wiki after publishing. Do not create release tags or publish legacy release artifacts as part of redesign work.
