# TTDD Audit Environment & Pinned Toolchain Record (§1 & §1b)

## 1. Host Assignment (§1b)

| Role | Host | Hardware | OS | Notes |
|---|---|---|---|---|
| **Primary Audit Host** | `node1` | Apple Mac mini (M2, 8-core CPU [4P+4E], 10-core GPU, 16-core ANE, 8 GB unified memory, 256 GB NVMe SSD) | `macOS 27.3 (Build 26C62)` | Runs all Phase A baseline builds/scanners/coverage, Phase B/C unit/integration/sanitizer runs, and Phase D convergence verification in isolated directory `~/Downloads/TTDD/audit-workspace`. At most one heavy job runs concurrently on this 8 GB host (§1b). |
| **Independent Verification Host** | `node2` | Apple Mac mini (M2, 8-core CPU [4P+4E], 10-core GPU, 16-core ANE, 8 GB unified memory, 256 GB NVMe SSD) | `macOS 27.3 (Build 26C62)` | Runs the single clean Phase E verification from a fresh clone in `~/Downloads/TTDD/audit-verify-phase-e`. |
| **Editing / Git Workstation** | MacBook | Apple Silicon Mac | `macOS 27.3 (Build 26C62)` | Source editing and git commit management on branch `audit/2026-12-14` only; per `AGENTS.md`, no TT/TTDD test, inference, or benchmark binaries are executed on the MacBook. |

- **Live Runtime Protection (§0 & `AGENTS.md`):** Deployed production `~/Downloads/TTDD/bin/ttdd` and installed `~/Downloads/TTDD/models/*` packages on `node1`–`node4` are never modified, restarted, or overwritten by this audit.

---

## 2. Pinned Toolchain & Scanner Versions (§1)

One pinned version per language and scanner class is enforced across `node1` (primary) and `node2` (Phase E independent verification):

| Category | Language | Tool | Pinned Version | Install Method | Verified Hosts |
|---|---|---|---|---|---|
| Compiler & Type / Concurrency Checker | Swift (`Swift 6` mode) | `Apple Swift` (`Xcode 27.3`, Build `27C47`) | `6.4.4 (swiftlang-6.4.4.3.6 clang-2100.5.3.3)` (`swift-driver 1.168.6`) | System `/Applications/Xcode.app` (`xcodebuild -version`, `swift --version`) | `node1`–`node4`, MacBook |
| Formatter | Swift | `xcrun swift-format` | `6.4.4` | Bundled in Xcode `27.3` toolchain | `node1`–`node4`, MacBook |
| Linter (`--strict`) | Swift | `swiftlint` | `0.65.1` | Homebrew (`/opt/homebrew/bin/swiftlint`) | `node1`, `node2`, MacBook |
| Sanitizer | Swift | Swift Thread Sanitizer (`TSan`) | Xcode `27.3` (`swift test --sanitize=thread`) | Bundled in Xcode `27.3` toolchain | `node1`, `node2` |
| Compiler (`-std=c99 -pedantic-errors`) | C (Tier A) | `Apple clang` | `21.0.0 (clang-2100.5.3.3)` | Bundled in Xcode `27.3` toolchain | `node1`–`node4`, MacBook |
| Formatter | C | `clang-format` | `23.1.7` | Homebrew (`/opt/homebrew/bin/clang-format`) | `node1` (`node2` synced for Phase E) |
| Static Analyzer / Linter | C (Tier A) | `cppcheck` | `2.23.0` | Homebrew (`/opt/homebrew/bin/cppcheck`) | `node1` (`node2` synced for Phase E) |
| Sanitizers | C (Tier A) | Clang `ASan + UBSan` | `clang 21.0.0` (`-fsanitize=address,undefined`) | Bundled in Xcode `27.2` toolchain | `node1`, `node2` |
| Runtime | Python | `python3` (+ isolated audit venv `~/Downloads/TTDD/.audit-venv` with `numpy`) | `Python 3.15.3` | Homebrew (`/opt/homebrew/bin/python3`) + `python3 -m venv` | `node1` (`node2` synced for Phase E) |
| Formatter & Linter | Python | `ruff` | `0.17.7` | Homebrew (`/opt/homebrew/bin/ruff`) | `node1` (`node2` synced for Phase E) |
| SAST (Tier A + Tier B) | Swift, C, Python, Shell | `semgrep` | `1.189.0` | Homebrew (`/opt/homebrew/bin/semgrep`) | `node1` (`node2` synced for Phase E) |
| Dependency / CVE Scanner | SwiftPM / Lockfiles | `osv-scanner` | `2.7.1` | Homebrew (`/opt/homebrew/bin/osv-scanner`) | `node1` (`node2` synced for Phase E) |
| Secret Scanner (Full History) | All | `gitleaks` | `8.30.1` | Homebrew (`/opt/homebrew/bin/gitleaks`) | `node1` (`node2` synced for Phase E) |

> **Python `pip-audit` note (§1):** Per §1 ("Run `pip-audit` once at baseline if a requirements/lock file exists"), the repository contains zero `requirements*.txt`, `pyproject.toml`, `Pipfile.lock`, `poetry.lock`, or `uv.lock` files (`Package.resolved` is the sole lockfile and is scanned with `osv-scanner 2.7.1`).

---

## 3. Exact Host Verification Outputs (`node1`–`node4` & MacBook, Upgraded 2026-12-21)

### `sw_vers` (`node1`–`node4` & MacBook)
```text
ProductName:		macOS
ProductVersion:		27.3
BuildVersion:		26C62
```

### `xcodebuild -version` (`node1`–`node4` & MacBook)
```text
Xcode 27.3
Build version 27C47
```

### `swift --version` (`node1`–`node4` & MacBook)
```text
swift-driver version: 1.168.6 Apple Swift version 6.4.4 (swiftlang-6.4.4.3.6 clang-2100.5.3.3)
Target: arm64-apple-macosx27.3.0
```

### `clang --version` (`node1`–`node4` & MacBook)
```text
Apple clang version 21.0.0 (clang-2100.5.3.3)
Target: arm64-apple-darwin27.3.0
```

---

## 4. Remote Host Installation Log (§1b)

### `node1` (Installed during Phase A discovery)
- Installed via Homebrew (`/opt/homebrew/bin/brew install`):
  - `swiftlint` (`0.65.1`)
  - `clang-format` (`23.1.7`)
  - `cppcheck` (`2.23.0`)
  - `ruff` (`0.17.7`)
  - `gitleaks` (`8.30.1`)
  - `osv-scanner` (`2.7.1`)
  - `semgrep` (`1.189.0`, bringing Homebrew formula dependency `python@3.15` `3.15.3`)
- Isolated audit workspace created at `~/Downloads/TTDD/audit-workspace` (temporary; cleaned up after Phase E).
- Isolated Python test virtual environment `~/Downloads/TTDD/.audit-venv` created for unit tests requiring `numpy` (`tools/tests/test_ane_projection_export.py`); cleaned up after Phase E.

### `node2` (Independent Verification Host)
- Pre-existing verified base toolchain: `macOS 27.2.1 (26B131)`, `Xcode 27.2 (27B52)`, `Apple Swift 6.4.2`, `Apple clang 21.0.0`, `xcrun swift-format 6.4.4`.
- Matching CLI scanner formulas (`swiftlint 0.65.1`, `clang-format 23.1.7`, `cppcheck 2.23.0`, `ruff 0.17.7`, `gitleaks 8.30.1`, `osv-scanner 2.7.1`, `semgrep 1.189.0`) and `~/Downloads/TTDD/.audit-venv` (`numpy`) are installed prior to the single clean Phase E run in `~/Downloads/TTDD/audit-verify-phase-e` and cleaned up post-verification.

## Phase B resumption on 2026-12-14

- With explicit owner approval, stopped the four serving processes after verifying their paths and rank PID files. Recovery arguments remain node-local under `~/Downloads/TTDD/logs`. The command log is in the ledger. Leave services stopped pending owner direction and full cluster preflight.
- On node1 the interrupted mixed-sanitizer build had unsigned XCTest bundles. Used separate SwiftPM scratch directories under `~/Downloads/TTDD/audit-workspace/.build/` for TSan, ASan/UBSan and coverage. No installed model or executable was replaced.
- Created a Python 3.15.3 virtual environment at `~/Downloads/TTDD/audit-workspace/.build/audit-python` on node1 with `python3 -m venv` and installed the NumPy 2.5.5 wheel with pip for placement tests. The test corpus uses the Q8 package layout.
- Installed ml_dtypes 0.7.0 and safetensors 0.8.0 binary wheels with pip in the same isolated node1 environment to run the checksum tests. Temporary Python files use `.build/audit-tmp` in the audit workspace.

### Independent host preflight correction

The earlier “synced for Phase E” annotations described planned state. On 2026-12-14 node2 had Xcode 27.2 (27B52), Swift 6.4.2 and Homebrew Python 3.15.2, with seven audit commands missing from PATH. The following installations were made on node2 for verification.

- Homebrew installed SwiftLint 0.65.1, clang-format 23.1.7, cppcheck 2.23.0 with tinyxml2 11.0.0, Ruff 0.17.7, osv-scanner 2.7.1 and Gitleaks 8.30.1. Auto-update, cleanup and dependent upgrades were disabled.
- A Homebrew Semgrep installation would have upgraded five shared dependencies. Instead the preinstalled uv 0.12.15 bootstrapped uv 0.13.15 in `~/Downloads/TTDD/audit-verification-tools/bootstrap`. The latter installed managed CPython 3.15.3 in the same project-local tools directory. Virtual environment `checks` holds NumPy 2.5.5, ml_dtypes 0.7.0 and safetensors 0.8.0. Virtual environment `sast` holds Semgrep 1.189.0 and its dependencies. Install transcript is `tools-setup.log` in that directory. All seven commands and the audit Python version were verified independently.
- For the Q8 placement suite, each source host verifies its installed dense file against the SHA-256 in its receipt before exporting its original manifest and a contiguous prefix through the last requested placement. The receiver checks the manifest and prefix digests. Rank 2 includes all dense records for layers 0 and 3. Other remote ranks need only shared layer 0. These are isolated test inputs, never installed packages. The four-rank placement tests verify the rank identities, dimensions and shared-stage assembly.

### Owner pause on 2026-12-14

All four Macs acknowledged shutdown and were unreachable over SSH afterward. The active sanitizer run and its queued follow-ups were stopped. No deployment, service restart, or independent Phase E run occurred. The node1 and node2 workspaces retain the isolated tools, fixtures and logs for resumption. The integrated ASan log is at `~/Downloads/TTDD/audit-workspace/.build/resume-full-asan.log` on node1. The first coverage run predates subsequent edits and is not a final qualification. Use the ledger for the remaining gates.

The audit is based on `1313b080`. GitHub main advanced separately to `4f4b4b66` during the audit. The `start-ttdd.sh` owner-action fix is included on this audit branch; review that delta before any eventual integration.

### Focused verification after the 2026-12-14 restart

The owner directed the audit to concentrate on code defects and stop running full-model passes. Task #0026 records this change. The interrupted unfiltered sanitizer run is not a pass. Focused source coverage is reported separately from the original full-suite baseline. The scripts and tests remain available without exclusions in the repository.

- On node1 the selected Swift tests run sequentially under Address Sanitizer with C Undefined Behavior Sanitizer, Thread Sanitizer and LLVM coverage. Each mode uses a separate SwiftPM scratch path and three build jobs. The initial selection is recorded in #0026. After the convergence finding, add `GDNSnapshotTests` to that selection. The new test injects ordinary Swift values and an allocation error, without a model or a Metal workload.
- Use Python 3.15.3 with the verified Q8 fixture roots for normal and optimized unittest discovery. The launcher tests replace SSH with a local test double. No deployment, service launch, inference or four-node workload is required.
- The standalone Swift scripts and package manifest are now included in strict lint and format checks. Typecheck the three changed allocation and argument probes with `swiftc -typecheck -swift-version 6 -strict-concurrency=complete -warnings-as-errors`.
- C++17 checks use Apple Clang, clang-format and Cppcheck as pinned above. LZ4 1.11.1 and Zstandard 1.6.0 were already installed via Homebrew on both hosts. For Objective-C++ ARC syntax checks use the Brotli 1.2.1 headers from the upstream tag archive, verified against the Homebrew formula SHA-256 `98d35d11a78dc453aebb7d10c3748f3f73ff78c8267c0dc697b8631f67bf7e8f`. Extract only the include directory inside the audit build tree. No system library changes.
- The offline codec harness uses Clang C++17 with `-O2 -DNDEBUG -fsanitize=address,undefined`. It fills the two record widths with deterministic byte patterns, verifies full reconstruction and changes a padding byte to exercise rejection. The standalone Objective-C++ checks exercise success, exactly-once side effects and failure under NDEBUG without invoking benchmark entry points.
- The initial 341-rule Semgrep scan after the recovered JSON reported three parser limitations in the two shell scripts and the C format macros. Native syntax checks, strict compilation and manual review supplement these locations per #0022. The incremental Gitleaks report for the first 22 audit commits flagged the baseline report quoting an existing Swift identifier. This is the already classified false positive from the full-history scan. No scanner rule was disabled.

### Independent tokenizer fixture (#0042)

The first fresh node2 clone built successfully. Four tests in OpenAIServiceTransportTests skipped because the local tokenizer link resolves to a missing target. The explicit 208-pass gate rejected that run. For Swift tests only, set `CFFIXED_USER_HOME=$HOME/Downloads/TTDD/audit-verification-tools/check-home`. Its isolated `Downloads/TTDD/models/qwen38-flash-next-hybrid/tokenizer` folder holds only the four files tokenizer.json, tokenizer_config.json, config.json and chat_template.jinja, copied from node1 with all four SHA-256 values checked. All 11 service transport tests then passed with no skips. No weights, source edits, skip changes, live model link changes or deployments were needed. The complete independent focused check must start from a new clone.

### Final independent harness configuration (#0043)

The tokenizer-only check passed, but the next integrated attempt revealed that the long Foundation home exceeded the Unix socket path limit. Use a short isolated directory at `~/Downloads/TTDD/.audit42` with its Downloads link pointing to `~/Downloads/TTDD/audit-verification-tools/check-home/Downloads`. Resolve that short absolute directory before invoking SwiftPM. Set **both** HOME and CFFIXED_USER_HOME to the same short path for the Swift test invocation. This keeps the C and Swift peers in the same socket namespace. The unchanged 208-test selection passed on node2 after this correction. The setting is scoped to the audit command only.

---

## Static-only review cycle — 2026-12-14

### Scope and revision

- **Working branch:** local `audit/2026-12-14`, created from `4e8bd3015f03e5cb6f031b8bcb68e5764a760852` (the audited `audit/2026-12-13` tip and merge-base of `origin/main`).
- **Worktree:** `start-ttdd.sh` was originally untracked user work; the owner later authorized its process-identity and loopback/network-exposure fixes, so it is now tracked on the audit branch.
- **Active first-party code denominator:** 129 `Sources/` files, 89 `Tests/` files, 53 non-test `tools/` files, 16 `tools/tests/` files and 17 benchmark source/config files — 305 files. See `AUDIT/coverage.md`.
- **Excluded from line-by-line review:** `legacy/pre-redesign/` (frozen historical archive; 868 files), vendored implementations (provenance hash check only), documentation prose, benchmark result data, model blobs and media fixtures. These exclusions are coverage gaps, not clean bills of health.

### Method actually used

- Manual source reading, cross-file symbol/reference tracing, and cold re-reading of every modified file.
- Read-only Git metadata/history inspection (`git`, version `2.56.1`), text search (`grep`, BSD 2.6.0), line counting (`wc`) and SHA-256 verification of the 17 files listed in `Vendor/TB4Net/PROVENANCE.json`; all 17 matched.
- A one-off Python 3.15.2 standard-library helper was used only to parse/write `AUDIT/ledger.json` and generate `AUDIT/ledger.md` and `AUDIT/coverage.md`. It imported no repository module and executed no repository code. The repository's own `tools/render_audit_ledger.py` and all other project scripts were **not** run.
- A high-signal credential-pattern text/history sweep was performed for `github_pat_`, `ghp_`, `AKIA`, `sk-*`, private-key headers and common token prefixes. No high-confidence match was found in active tracked files or available history; this is a limited pattern sweep, not proof of secret absence. The legacy archive and binary media were not individually audited for secrets.
- During the static-review pass no SSH, network, node, container, VM, service, deployment, package installer, compiler, linker, sanitizer, linter, formatter, test runner, benchmark, emulator, debugger or profiler was used. Post-review residual remediation and runtime verification later used the public HF tree API for the shipped shard manifest, the Python ANE exporter plus `xcrun coremlcompiler` for the local `moeSharedGateProj` artifact, and the node build/benchmark path described in report §7.

### Execution ban compliance

**During the static-review pass, no TTDD application, Swift build, test suite, sanitizer, benchmark or runtime verification was performed.** Post-review residual remediation used the HF tree API and the Python/CoreML ANE conversion path; post-review runtime verification then built the release binary on node1, deployed it to node1–node4 and ran the canonical serving benchmark (report §7). The full Swift test suite, sanitizers, swift-format and broader runtime verification remain **NOT RUN**; the release build itself passed its strict SwiftLint gate. **ANE integration is deferred by owner direction (2026-12-14) with no plan to implement at this stage.**

### Static-only limitations

- Declared Swift/C/Python configuration was inspected as text; effective compiler enforcement and warning counts are unverified.
- Metal behavior, BPF/kernel behavior, concurrency timing, filesystem races, command-buffer error states and media behavior remain runtime obligations. ANE integration is deferred by owner direction (2026-12-14; no plan at this stage); static ANE placement/exporter work remains `DONE (STATIC)`.
- The reviewers read the assigned source fully where marked `COMPLETE`; unresolved gaps are enumerated in `AUDIT/coverage.md`.
