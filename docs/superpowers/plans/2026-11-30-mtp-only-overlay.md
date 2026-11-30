# MTP-Only Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and strictly verify four deterministic BF16 MTP-only packages cryptographically bound to the verified base package cluster.

**Architecture:** A separate overlay manifest/receipt schema binds the base `ClusterIdentity`, original MTP SHA-256, four ranks, and overlay package identities. `V3PackageWriter` supplies aligned payload placement; the existing whole-tensor four-rank MTP correctness policy is preserved without copying base payloads.

**Tech Stack:** Swift 6.4, Foundation, existing Core/Package/Packer primitives, XCTest.

**Spec:** User request for base-bound, MTP-only, deterministic overlays and strict validation.

## Global Constraints

- Preserve all 31 original tensors as BF16 with exact names, shapes, and bytes.
- Keep `phaseB2Ready = false`; do not claim draft execution.
- No base payload duplication, legacy code copying, nodes, branches, README edits, push, or original/full-package deletion.

## Review Focus

- Wrong or MTP-bearing base clusters must fail before output publication.
- Missing ranks, duplicate ranks/tensors, symlinks, and changed payload hashes must fail strict loading.
- A round trip must reconstruct every original source byte, excluding only defined alignment padding.
- Canonical output must be byte-identical across independent builds.
- CLI success and failure must report exact per-node byte totals without modifying inputs.

### Task 1: Overlay format and strict loader

- [ ] Add failing tests for four-rank replication, original-byte round trip, no base payload, canonical determinism, and `phaseB2Ready=false`.
- [ ] Run the focused tests and confirm failure because the overlay API is absent.
- [ ] Implement manifest/receipt types, base-bound package identities, packer, and strict cluster loader.
- [ ] Add failing corruption/wrong-base/incomplete/duplicate/symlink tests, watch them fail where behavior is missing, then make all focused tests pass.
- [ ] Commit the tested format and loader.

### Task 2: CLI and real artifacts

- [ ] Add failing CLI pack/verify option tests, then implement `pack-mtp-overlay` and `verify-mtp-overlay`.
- [ ] Build the four real overlays from the original MTP and verified base packages; verify them again and record exact sizes and unchanged input hashes.
- [ ] Document design, layout policy, commands, and remaining execution gate; update the tracker and redesign index.
- [ ] Run the full serial suite, inspect the final diff/status, and commit documentation plus any remaining tested changes.
