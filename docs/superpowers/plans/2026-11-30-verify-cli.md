# Verify CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `ttdd verify --packages <root>` to strictly verify four local node packages and report their identities without model or network execution.

**Architecture:** Parse one required packages root in the existing manual CLI. Resolve `node1` through `node4` manifests with `PathContainment`, decode and validate them as one cluster, then call `PackageLoader.loadVerifiedNodePackage(root:clusterManifests:)` for every node before printing per-node package digests and the common cluster digest.

**Tech Stack:** Swift 6, Foundation, XCTest process tests, existing Packer and Package APIs.

**Spec:** User task: discover four contained node manifests, reject all invalid verification inputs, and print verified identities only on complete success.

## Global Constraints

- Stay on `main`; do not push, use nodes, execute models, or claim network/ring verification.
- Do not edit `README.md`.
- Keep test logs inside `.runtime/verify-cli` and run the full suite serially.

## Review Focus

- Manifest symlinks must fail during discovery, not be followed by `Data(contentsOf:)`.
- Malformed or duplicate manifests must fail before payload verification starts.
- A failure on any node must produce nonzero status, a clean `verify failed:` diagnostic, and no partial success report.
- Success output must use the manifest-authenticated package digests and common `ClusterIdentity.canonicalDigest()`.

---

### Task 1: Verify command

**Files:**
- Modify: `Sources/CLI/main.swift`
- Create: `Tests/PackerTests/CLIVerifyTests.swift`

**Interfaces:**
- Consumes: `PathContainment.resolveContainedFile(relativePath:under:)`, `NodePackageManifest.validateCluster(_:)`, `PackageLoader.loadVerifiedNodePackage(root:clusterManifests:)`.
- Produces: `ttdd verify --packages <root>` with four `verified nodeN ... package=<digest>` lines and one `cluster digest=<digest>` line.

- [x] Write process tests for success, required/duplicate/unknown arguments, missing package, duplicate and malformed manifests, manifest and package-directory symlinks, unverified state, payload tamper, and cluster identity mismatch.
- [x] Run `swift test --filter CLIVerifyTests` and confirm RED because `verify` is unrecognized.
- [x] Add strict `--packages` parsing, contained manifest discovery, cluster validation, four strict loads, and deferred success output.
- [x] Run focused tests and confirm GREEN.
- [x] Run `swift test --no-parallel` with output captured in the checkout, audit the diff, and commit locally on `main`.
