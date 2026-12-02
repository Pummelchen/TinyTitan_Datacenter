# Distributed one-layer CLI and parity gate — 2026-12-01

> **Current status:** the observation/capture implementation below is published, but no real one-layer parity pass exists. A later physical 48-layer run diverged from the frozen TT second token. Baseline `0d99dd7b` matched that token twice; B2 and both HEAD arms subsequently reproduced the divergence `[3709, 1, 248045, 1, 11069, 328, 248044]`. See [the current status](2026-12-02-current-status.md).

## Implemented

`ttdd run-layer --rank <0...3> --layer <0...47> --expected <capture>` now has a strict production path with optional `--packages` and `--capture`.

- Loads expected captures through the common strict TT/normalized adapter and selects every tensor/decision belonging to the requested layer.
- Requires ordered contiguous positions with an exact 10,240-element layer-entry residual at every executed position. Sparse bounded captures are rejected because GDN/QSA state and PLE history cannot skip tokens.
- Verifies the local package and requested rank, validates local placement coverage/ranges/overlap, then creates the fail-closed TB4Net transport and coordinated runtime.
- Executes real `DistributedBackend.execute` with the shared layer executor; layer 1 uses the real PLE path and previous-token history.
- Builds normalized actual captures from the exact distributed observation surface. Tensor quantities are derived from names, not trusted from the expected capture, so tolerances cannot be smuggled into a comparison.
- Keeps layer-1 entry/PLE input pre-PLE while attention consumes post-PLE residual. QSA selection order, route order, and PLE row identity remain exact.
- Uses coordinated abort on execution, observation, output, and comparison failures while preserving the original error. Backend initialization failure after connection follows the same path.
- Writes capture output atomically through symlink-safe containment under `~/Downloads/TTDD`.
- Reconstructs exact 10×640 FP16 routed activations in route-slot/whole-expert order from the rotated distributed slices. This observation-only gather is enabled for `run-layer`, bounded to 3,840 contributed bytes per rank, and does not add a collective to normal inference.

Unsupported observations fail explicitly before runtime. Routed activations are now supported exactly; raw routed gate/up and PLE gather/key/value/gated/convolution tensors are not fabricated. The layer-1 full-surface gate remains open until those are implemented.

## Verification

The implementation has watched RED failures on node2 and final green results on both node2 and node3. The corrected base path passed 13/13 process-level and 20/20 direct tests. Routed activation observation subsequently passed 6/6 observation tests, 15/15 neighboring runtime tests, 14/14 standard CLI tests, and 22/22 direct tests on each node. Compilation used warnings-as-errors. Tests execute only on nodes from compiled bundles; no source tree is deployed.

These tests cover arguments, selected-layer coverage, input ordering/contiguity, residual shape, quantity/tolerance enforcement, PLE identity and entry semantics, output containment/symlinks, local manifest coverage, coordinated abort, and original-error preservation. They do not constitute a real model-layer run.

## Remaining gates

- Real GDN and QSA model parity on the physical four-node ring, with loaded slowest-node timing ledgers.
- Complete the layer-1 PLE tensor surface and any required routed raw-projection observations.
- Sparse capture support requires a full sequential state/input design; skipping positions is forbidden.
- Remote authoritative/replica coverage still requires a four-manifest validation mechanism; local manifests must not invent remote evidence.
- No 48-layer result, memory qualification, or decode tok/s claim follows from this implementation.
