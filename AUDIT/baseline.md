# TTDD Phase A Baseline Metrics (§3)

Recorded once on primary host **`node1`** (`macOS 27.2.1`, `Xcode 27.2`, `Apple Swift 6.4.2`, `Apple clang 21.0.0`, `Python 3.15.3`) at baseline commit `1313b0807a9062e0857612dc56d6a5f7bb62fa5a` (branch `audit/2026-12-13`).

Per §3: **No later state may be worse on any metric without a justified numbered task.**

---

## 1. Language Standards Actually in Force at Baseline (`1313b080`) vs. §1 Required Standard

| Language |Toolchain on `node1` | Baseline Build Config (`1313b080`) | §1 Required Standard & Baseline Gap |
|---|---|---|---|
| **Swift** | `Apple Swift version 6.4.2` (`Xcode 27.2`, `27B52`) | `swift-tools-version: 6.4`, `.swiftLanguageMode(.v6)` (`SWIFT_VERSION = 6.0`), `.unsafeFlags(["-warnings-as-errors"])` (`SWIFT_TREAT_WARNINGS_AS_ERRORS = YES`); explicit `-strict-concurrency=complete` was not passed separately (covered by Swift 6 language mode, now explicitly added in `Package.swift`). No committed `.swift-format` or `.swiftlint.yml`. | Adding `-strict-concurrency=complete` compiles cleanly (`0` warnings/errors). Adding `.swiftlint.yml` (`swiftlint lint --strict`) exposes **473 serious violations** (`441 force_unwrapping`, `11 implicitly_unwrapped_optional`, `9 force_try`, `4 force_cast`, `3 fallthrough`, `5` style rules). |
| **C** | `Apple clang version 21.0.0 (clang-2100.4.1.1)` | `TB4NetC` compiled only with `cSettings: [.unsafeFlags(["-O2"])]`; `TB4NetSwiftC` had no explicit C standard or warning flags. | Enforcing strict C99 (`-std=c99 -pedantic-errors -Werror -Wall -Wextra -Wshadow -Wconversion -Wsign-conversion -Wcast-qual -Wwrite-strings -Wformat=2 -Wstrict-prototypes -Wmissing-prototypes`) passes on `TB4NetSwiftC.c`, `tools/tb4net_layer_probe.c`, and `tools/tb4net_saturation.c` (`0` errors), and fails on `Sources/TB4NetC/TB4NetMessageChannel.c` (**9 errors**: 7 C11 `_Atomic`, 1 C11 `_Thread_local`, 1 `-Wcast-qual` on `LLADDR`) and `tools/tests/tb4net_bpf_fault.c` (**1 error**: C11 `_Atomic`). |
| **Python** | `Python 3.15.3` (`/opt/homebrew/bin/python3`) | No committed `ruff.toml`. `python3 -m compileall -q tools benchmark` exits `0`. | Enforcing `ruff check --config ruff.toml tools benchmark` reports **224 findings** across `tools/` and `benchmark/`. |

---

## 2. Build & Compiler Warning Baseline (`1313b080`)

| Build Target / Command | Result at Baseline (`1313b080`) | Warning Count | Error Count |
|---|---|---:|---:|
| `swift build` (Debug, unmodified `Package.swift`) | **PASS** | `0` | `0` |
| `swift build -c release` (Release, unmodified `Package.swift`) | **PASS** | `0` | `0` |
| `swift build` with §1 `Package.swift` (`-strict-concurrency=complete` + `strictC99Flags`) | **FAIL** (`TB4NetC` C11 extensions + `-Wcast-qual`) | `0` | `9` (in `TB4NetMessageChannel.c`) |
| Standalone C99 tools (`tools/tb4net_layer_probe.c`, `tools/tb4net_saturation.c`) with `strictC99Flags` | **PASS** | `0` | `0` |
| Standalone C99 test (`tools/tests/tb4net_bpf_fault.c`) with `strictC99Flags` | **FAIL** (`_Atomic int`) | `0` | `1` |

---

## 3. Test Suite & Code Coverage Baseline (`node1`)

### 3a. Swift Test Suite (`swift test --enable-code-coverage`)

| Test Bundle | Executed | Passed | Skipped (`XCTSkip`) | Failed | Notes |
|---|---:|---:|---:|---:|---|
| `CoreTests.xctest` | 15 | 15 | 0 | 0 | Clean |
| `PackageTests.xctest` | 24 | 24 | 0 | 0 | Clean |
| `TransportTests.xctest` | 22 | 22 | 0 | 0 | Clean |
| `TB4NetSwiftTests.xctest` | 23 | 23 | 0 | 0 | Clean |
| `TB4NetTests.xctest` | 55 | 55 | 0 | 0* | *Failed 1 case when macOS `.DS_Store` existed in `Vendor/TB4Net` (`TB4NetImportTests.swift:66` did not skip `.DS_Store`); passed `55/55` once `.DS_Store` removed (tracked as hygiene hardening task). |
| `MetalBackendTests.xctest` | 34 | 32 | 2 | 0 | 2 opt-in paired benchmark gates skipped by design unless env knob set |
| `PackerTests.xctest` | 82 | 80 | 2 | 0 | 2 real-MTP safetensors diagnostic tests skipped when raw 250 GB HF safetensors absent |
| `RuntimeTests.xctest` | 426 | 419 | 7 | 0* | *4 `MediaInputTests` cases initially failed before git-tracked `media_test/` fixtures were synced to `audit-workspace`, then passed `8/8` (`6` passed, `2` env/sidecar `XCTSkip`s; `5` ANE sidecar integration tests skipped without optional sidecar dir). |
| **Total Swift Tests** | **681** | **670** | **11** | **0** | All 670 active Swift tests pass on `node1` (`vm.swapusage: 0.00M`). |

### 3b. Baseline Code Coverage (`xcrun llvm-cov report` across all 8 `.xctest` bundles, `Sources/` only, excluding `.build/` & `Tests/`)

| Metric | Total Count | Covered | Missed | Baseline Coverage % |
|---|---:|---:|---:|---:|
| **Regions** | 23,278 | 11,392 | 11,886 | **48.94%** |
| **Functions** | 4,820 | 2,850 | 1,970 | **59.13%** |
| **Lines** | 54,452 | 25,868 | 28,584 | **47.51%** |

*(Regression yardstick: post-remediation coverage across `Sources/` must be `>= 48.94%` regions, `>= 59.13%` functions, and `>= 47.51%` lines.)*

### 3c. Python Test Suite (`python3 -m unittest discover -s tools/tests -p "test_*.py" -v`)

| Metric | Count | Details |
|---|---:|---|
| **Discovered / Executed** | 36 | `tools/tests/test_*.py` |
| **Passed** | 30 | `test_build_m2_release.py`, `test_prepare_qwen38_checksums.py`, `test_tt_mtp_capture_*.py`, `test_tt_node_reference.py` |
| **Skipped** | 4 | Optional external fixture skips |
| **Failed** | 1 | `test_throughput_ledger.py::ThroughputLedgerTests::test_writes_complete_matched_run_record` (`tools/throughput_ledger.sh:40` `/dev/bpf0` SSH probe unhandled by mock `fake_ssh`) |
| **Errors** | 1 | `test_ane_projection_export.py` (`ModuleNotFoundError: No module named 'numpy'` on bare Homebrew Python 3.15; also hardcodes `node3` path) |

---

## 4. Linter, Formatter, SAST, CVE, and Full-History Secret-Scan Baseline (`node1`)

### 4a. SwiftLint (`swiftlint lint --strict --config .swiftlint.yml`)
- **Total Violations:** **473** (all elevated to serious under `--strict`) across 215 Swift files:
  - `force_unwrapping`: **441** (`217` in `Sources/`, `224` in `Tests/`)
  - `implicitly_unwrapped_optional`: **11**
  - `force_try`: **9** (`2` in `Sources/`: `Sources/Core/Identity.swift:117`, `Sources/Packer/MTPIntegrationTypes.swift:52`; `7` in `Tests/`)
  - `force_cast`: **4** (in `Tests/`)
  - `fallthrough`: **3**
  - Minor structural rules (`redundant_discardable_let`, `unused_optional_binding`, `for_where`, `syntactic_sugar`): **5**

### 4b. Python Ruff (`ruff check --config ruff.toml tools benchmark`)
- **Total Findings:** **224**
  - `PT009` (`unittest` assertion style): `122`
  - `S101` (`assert` in non-test scripts): `26`
  - `E702` (multiple statements on one line): `22`
  - `PLW1510` (`subprocess.run` without explicit `check`): `13`
  - `PT027` (`unittest` `assertRaises`): `13`
  - `B905` (`zip()` without `strict=`): `7`
  - `E402` (module import not at top of file): `7`
  - `E741` (ambiguous variable name): `7`
  - `F401` (unused import): `4`
  - `B007` (unused loop control variable): `3`

### 4c. C Static Analyzer (`cppcheck --enable=warning,performance,portability --std=c99 --error-exitcode=1 Sources/TB4NetC Sources/TB4NetSwiftC`)
- **Total Findings:** **0**

### 4d. SAST (`semgrep scan --config .semgrep.yml --config p/default --error Sources tools`)
- **Total Findings:** **7**
  - `python.lang.security.audit.dynamic-urllib-use-detected` (`4` instances): `tools/extract_qwen38_vision.py` (2) and `tools/fetch_promoted_subset.py` (2) — `urllib.request.urlopen` without explicit `https://` scheme allowlist check.
  - `bash.lang.security.ifs-tampering.ifs-tampering` (`3` instances): `tools/install_models.sh:170, 248, 275`.

### 4e. Dependency / CVE Scan (`osv-scanner scan source -r .`)
- **Active Project (`Package.resolved`, 8 packages):** **0 vulnerabilities**
- **Retired Historical Archive (`legacy/pre-redesign/Package.resolved`, 11 packages):** **3 vulnerabilities** in `swift-nio 2.99.0`:
  - `GHSA-cq87-8r7h-962v` (CVSS 7.5)
  - `GHSA-r3rc-9hpw-54v9` (CVSS 5.3)
  - `GHSA-rj37-6j9x-74q6` (CVSS 5.3)
  - *(2026-12-14: owner-authorized remediation task 0009 bumps this historical archive pin to `swift-nio 2.100.0`, where all three advisories are fixed. Root `Package.swift` still does not depend on swift-nio. No osv-scanner rerun was performed.)*

### 4f. Full-History Secret Scan (`gitleaks detect --source . --no-banner --redact`)
- **Commits Scanned:** `2,218` commits (`45.66 MB`)
- **Confirmed Secrets:** **0**
- **Heuristic False Positives Inspected:** `20` `generic-api-key` regex matches (`17` deterministic 64-hex SHA-256 benchmark output hashes in `benchmark/results/2026-12-04/*.json`, `1` Swift identifier `key = weights.keyBF16` in `DistributedBackend.swift:5213`, `2` historical model/test strings). Zero live or historical credentials exist in git history.

---

## Appendix: Comment Marker Census (§5)

Per §5, `TODO`/`FIXME`/`HACK`/`XXX`/`WIP`/`STUB` markers are not grepped as a task source and are listed once here for visibility only:
- `Sources/`: `0`
- `Tests/`: `0`
- `tools/tt-node-reference/build.sh`: `1`
- `benchmark/results/2026-12-03/ring-trace/OUTCOME.md`: `1`

---

## Static-only baseline — 2026-12-14

- **Reviewed tree:** `4e8bd3015f03e5cb6f031b8bcb68e5764a760852` on local branch `audit/2026-12-14`, plus the static-review edits recorded in `AUDIT/ledger.json` and the untracked `start-ttdd.sh` (identical to its `origin/main` file).
- **Declared Swift configuration (text inspection):** `swift-tools-version: 6.4`, `.macOS(.v26)`, Swift 6 language mode and `-strict-concurrency=complete -warnings-as-errors` applied to every Swift target in `Package.swift`; no compiler was invoked, so effective enforcement is **NOT RUN / unverified**.
- **Declared C configuration (text inspection):** strict C99 (`-std=c99 -pedantic-errors -Werror -Wall -Wextra -Wshadow -Wconversion -Wsign-conversion -Wcast-qual -Wwrite-strings -Wformat=2 -Wstrict-prototypes -Wmissing-prototypes`) on both C targets; `TB4NetC` additionally has `-O2`. Standalone C tool flag expectations were inferred from scripts/audit history; no compiler was invoked.
- **Python configuration (text inspection):** `ruff.toml` selects `E,F,W,B,E722,S101,PT,PLW1510,DTZ`, targets `py312`, ignores `E501`, and exempts `tools/tests/*.py` from `S101`. No lint or Python execution occurred.
- **Dependency inventory:** root `Package.resolved` contains eight pinned entries (EventSource 1.6.1, swift-asn1 1.7.5, swift-collections 1.7.6, swift-crypto 4.5.2, swift-huggingface 0.13.0, swift-jinja 2.5.2, swift-transformers revision `2fa33e1f5e7131a7fc64c28e6d161dcec0d24820`, yyjson 0.12.0). No root `swift-nio`. The legacy snapshot is now pinned to `swift-nio 2.100.0` (task 0009 resolved); it remains outside the active build.
- **CI/workflows:** no workflow definitions are tracked; `.github/` contains only `traffic.json`.
- **Vendor integrity:** all 17 files listed in `Vendor/TB4Net/PROVENANCE.json` matched their recorded SHA-256 digests. The vendored code itself was not line-by-line reviewed.
- **Credential-pattern sweep:** no high-confidence token/private-key pattern matches in active tracked files or available history; limited manual pattern sweep only, not a full secret-scanner run.
- **Runtime metrics:** build results, compiler warnings, test pass/fail/skip counts, code coverage, sanitizer results, linter results, dependency-scan results, performance numbers and full-model parity are **NOT RUN** in this static cycle. The numeric baseline tables earlier in this file are historical records from the prior cycle, at their recorded revisions, and are not re-qualified.
