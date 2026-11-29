# TinyTitan Datacenter

TinyTitan Datacenter (**TTDD**) is between architectures. The previous implementation was retired on 2026-11-28 and is preserved only as a reference under `legacy/pre-redesign/`. A clean-sheet Qwen 3.8 architecture is proposed in `docs/redesign/2026-11-29-distributed-engine-design-v3.md` (V3, superseding V1/V2 based on `docs/redesign/2026-11-29-plan-v2-audit-and-benchmarks.md` and `docs/redesign/2026-11-29-plan-v3-reshaping-benchmarks.md`) and remains unapproved. Source-independent implementation was authorized on 2026-11-29; the current product code is limited to the versioned manifest and deterministic ownership foundations.

## Naming

- **TT** means TinyTitan, the single-Mac sister project.
- **TTDD** means TinyTitan Datacenter, this repository.
- Use these exact abbreviations in new code, documentation, tasks, and discussions. Historical `ttd` references inside the archive are preserved, not current naming.

## Repository state

- The root `Package.swift` uses Swift tools 6.4, Swift 6 language mode, macOS 26, and warnings as errors. It builds the `TTDDCore` and `TTDDPackage` libraries and their tests; there is no model runner or release target.
- Keep new implementation within the user's authorized task scope. Model-dependent execution remains gated on a completed, verified source install.
- Every project path on a node must be contained under `~/Downloads/TTDD`.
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
