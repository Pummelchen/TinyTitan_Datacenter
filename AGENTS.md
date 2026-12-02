# TinyTitan Datacenter

TinyTitan Datacenter (**TTDD**) implements the clean-sheet Plan V3 proposal in `docs/redesign/2026-11-29-distributed-engine-design-v3.md` (superseding V1/V2). The previous implementation is preserved only as a reference under `legacy/pre-redesign/`. The Qwen 3.8 hybrid SSDAI source and single-Mac TT baseline are verified. A physical 48-layer TB4Net runner exists and restores the frozen two-token TT prefix `3709,5513`; longer-reference correctness, zero-swap, and sustained 32K throughput are not qualified. Read `docs/redesign/2026-12-02-current-status.md` for the authoritative current state.

## Naming

- **TT** means TinyTitan, the single-Mac sister project.
- **TTDD** means TinyTitan Datacenter, this repository.
- Use these exact abbreviations in new code, documentation, tasks, and discussions. Historical `ttd` references inside the archive are preserved, not current naming.

## Repository state

- The root `Package.swift` uses Swift tools 6.4, Swift 6 language mode, macOS 26, and warnings as errors. It builds `Core`, `Package`, `Transport`, `TB4NetC`, `TB4Net`, `MetalBackend`, `Packer`, `Runtime`, and the `ttdd` CLI with tests. All four node base/overlay installations match their source hashes. Physical 48-layer execution and four-manifest startup exist; the frozen two-token prefix passes, while longer-reference parity, the real one-layer/32K gates, and the fresh current integrated node suite remain open.
- Keep new implementation within the user's authorized task scope. Model-dependent claims require the completed, verified source install and the corresponding real gate.
- TB4Net is the sole intended production transport. Its immutable upstream snapshot and provenance live in `Vendor/TB4Net/`; do not modify that vendored core. TTDD-specific message and ring adapters live in `Sources/TB4NetC/` and `Sources/TB4Net/`. Legacy TCP was removed after the replacement passed its correctness tests. Production traffic must use fail-closed Thunderbolt discovery, with no Wi-Fi/LAN/USB fallback.
- The MacBook is for source editing and building only. Do not execute TT/TTDD test, inference, capture, or benchmark binaries on it; run them only on the nodes. Existing local evidence remains historical and must not be extended with new local runs.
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
