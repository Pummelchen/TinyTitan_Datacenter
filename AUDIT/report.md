# TTDD Static Code Review Report — 2026-12-14

## 1. Scope, revision and coverage

- **Reviewed revision:** working tree based on `4e8bd3015f03e5cb6f031b8bcb68e5764a760852` on local branch `audit/2026-12-14` (created from the `audit/2026-12-13` tip, which is the merge-base of `origin/main`). The pre-existing untracked `start-ttdd.sh` was reviewed as user work and left unmodified.
- **Active first-party source/config denominator:** **308 files** — 133 `Sources/`, 90 `Tests/`, 52 non-test `tools/`, 16 `tools/tests/`, 17 benchmark source/config files.
- **Coverage in this static cycle:** **308 complete**, **0 partial**, **0 not reviewed**. Per-file status, reviewer scope and reasons are in `AUDIT/coverage.md`.
- **Material exclusions/gaps:** `legacy/pre-redesign/` (868 files, frozen archive), vendored implementations (provenance hash verification only), 118 documentation files (key claims cross-checked, not all prose), benchmark result data, model weights and media fixtures. These make the review **INCOMPLETE** as a full-repository coverage statement.

No repository code, executable, script, test, benchmark, build, compiler, sanitizer, linter, formatter, package installer, container, VM, network service or deployment was run. **NO APPLICATION, BUILD OR TEST EXECUTION PERFORMED.**

## 2. Findings and dispositions

The prior runtime-assisted audit ledger (tasks 0001–0043) is preserved. This static cycle added **88 tasks** (0044–0131), all with static evidence:

| Severity | Tasks | DONE (STATIC) | OPEN | REPORTED (OWNER ACTION) |
|---|---:|---:|---:|---:|
| S0 | 0 | 0 | 0 | 0 |
| S1 | 14 | 10 | 3 | 1 |
| S2 | 44 | 15 | 27 | 2 |
| S3 | 30 | 15 | 15 | 0 |
| **Total** | **88** | **40** | **45** | **3** |

Confidence for the new tasks: 72 `PROVEN STATIC`, 16 `HIGH CONFIDENCE`, 0 `SUSPECTED`. The prior ledger additionally retains 42 `DONE` (legacy runtime-assisted) and 1 `BLOCKED` item (legacy `swift-nio` advisories, task 0009).

### Unresolved S0/S1 items (must be handled first)

1. **0049 S1 — Batch prefill dispatches concurrent GDN kernels against duplicate per-stream state.** `Sources/Runtime/PipelineStageBatchExecutor.swift:442-484`; multiple tokens of one stream share the same in-place GDN conv/recurrent `MTLBuffer` while kernels run concurrently. Consequence: lost updates/wrong GDN outputs for `microBatch > 1`. Runtime verification required on nodes with a frozen parity gate.
2. **0050 S1 — Batch QSA raw indexer state is overwritten before earlier tokens consume it.** `PipelineStageBatchExecutor.swift:601-655`. A batch crossing an `indexerCompressRatio` boundary can give earlier tokens slots already overwritten by later tokens; wrong keep masks, sparse attention and logits.
3. **0051 S1/S2 — Expert slab pin generation is advanced before the prior half completes.** `PipelineStageBatchExecutor.swift:316-338,694-763`. Saturated caches can evict/overwrite experts still needed by an in-flight half.
4. **0112 S1 (REPORTED OWNER ACTION) — Non-root L2 MAC-unavailable fallback.** `Sources/TB4NetC/TB4NetMessageChannel.c:1675-1708,1915-1935`. Verified MAC mismatch and missing endpoint-IP-on-interface now fail, but `getifaddrs` returning no link-layer address (-1, documented as possible for non-root) is still accepted via the hardcoded table. Owner must decide whether to require MAC visibility/root or explicitly authorize the fallback.

- **0087 (now DONE (STATIC)):** verified MAC mismatch and endpoint IPv4-on-interface are now fail-closed; the non-root MAC-unavailable fallback is split to owner-action S1 task 0112.

The prior task 0009 remains blocked: 3 advisories in the frozen legacy `swift-nio 2.99.0` pin. It is not in the active release build; owner waiver or authorization is still needed.

### Notable unresolved S2 items

The ledger records 27 open S2 tasks (including follow-up 0110 for atomic Q3 publication, 0111 for direct NVMe request bounds and 0131 for atomic patch output). High-risk classes include: `serve-pipeline` request validation/fan-out state (`0063`), blocking/unbounded pipeline clients (`0064`), ANE placement verification gaps (`0067`), MTP cache/state/rollback consistency (`0068`), vision duration/transcode/memory bounds (`0077`), async NVMe/Metal I/O status and descriptor lifetime (`0078`), package/path TOCTOU and manifest-range validation (`0088`, `0089`), remote-shell environment interpolation (`0057`), prepare-snapshot publication/transport integrity (`0059`, `0060`), standalone C++ argument bounds (`0061`), and unauthenticated network exposure (`0079`, owner decision).

### Test and diagnostic gaps

The follow-up test-gap review records 12 test-correctness/coverage defects (0119–0130): zero-fixture prefill expert-union tests, sleep-based orchestration and prefetch assertions, an incorrect independent GDN oracle layout, weak MTP/BF16 and broadcast oracles, skipped tokenizer behavior tests, fixed loopback ports and inaccurate fixture errors. The standalone diagnostic review records six probe-only issues (0113–0118): the saturation receiver ignoring `--file`/hash comparison, missing finish acknowledgement, unacknowledged L2 jumbo claims, unverified IPv4 header checksums, an fd leak on bind failure and a potentially blocking accept. None is part of the production TTDD ring transport.

### Owner-action items

- **0056:** `start-ttdd.sh` uses substring `pgrep` and does not verify process identity before TERM/KILL or confirm the launched process survived. The file is uncommitted user work in this worktree, so it was not edited.
- **0112:** Non-root MAC-unavailable L2 identity fallback remains an owner decision (see S1 item above and task 0112).
- **0079:** The HTTP API is intentionally unauthenticated per `configs/opencode/README.md`; `start-ttdd.sh` binds `0.0.0.0` and `serve-pipeline` defaults to `0.0.0.0`. Owner must confirm trusted-network deployment or add firewall/auth/TLS/loopback policy.

## 3. Static corrections made in this cycle (all DONE (STATIC), runtime NOT RUN)

Local code/config corrections are recorded in commits **`e35b1ed429ea299f0f51d524391337630395f013`**, **`c5a29b825c9990c5a10079ee0217e3feea9db528`**, **`e10d5866d548d6bcbdcc49dfafb93a123c970a7d`**, **`3d9661e8ce40679c9cd756e3e6aaf6139295104d`**, **`ea310a7cfda46d0becf84420c579749d0155a74b`**, **`588afec1a20b1309d3ad55a046eb9b70850a3e82`**, **`134d7405794697622c60032d051386fe65b7c3eb`** and **`a60ee2942d5df767be1e4533083d8496b49deb36`** on `audit/2026-12-14` (not pushed). The audit evidence is committed separately.

| ID | Correction |
|---|---|
| 0044 | `OpenAIHTTPServer` now treats client read/poll socket failures and failed error-response writes as per-connection events, not cluster aborts. Regression test source added. |
| 0045 | `ServeCommand` rethrows streaming client `socketFailed` instead of calling `lifecycle.fail`, so an SSE disconnect no longer aborts the cluster. |
| 0046 | `serve-pipeline` rejects prompts at/over `maxContext`, rejects non-positive `max_tokens`, caps generation to remaining context, and engine/session capacity methods now throw rather than clamping silently. |
| 0047 | `prepare_qwen38.py` validates network-derived shard filenames as single safe path components before URL/write/delete/read use; unit test source added. |
| 0048 | The two GDN prep tests no longer overwrite GPU outputs with the baseline before comparison; GPU-vs-baseline and GPU-vs-expected assertions are both retained. |
| 0054 | `serve-pipeline` validates bind host parsing and rejects invalid/missing/unknown CLI values instead of silently defaulting or binding all interfaces. |
| 0055 | The M2 release builder no longer deletes the prior artifact/receipt before building; staging/validation occurs before replacement. |
| 0065 | Fractional positive request timeouts are rounded up instead of truncating to zero seconds. |
| 0070 | Pipeline QSA state cloning copies all affine scale/bias groups, not one quarter of the bytes. |
| 0071 | Pipeline/session sequence capacity growth rejects requests beyond `maxSeqLen`. |
| 0084 | Corrected `AUDIT/tool-coverage.md` to the committed Ruff configuration and removed duplicate SwiftLint opt-in/disabled rules. |
| 0085 | Batch QSA sparse-attention encoder now binds `keepFlags` at buffer index 13. |
| 0086 | Speculative-router scratch now allocates 60 slots (was 52; maximum used is slot 58). |
| 0098 | Route validation now requires a destination field; regression test source added. |
| 0052 | LZMESH sidecar entries are validated against SlicedExpertLayout geometry, staging limits and bin file size before reader creation; regression test source added. |
| 0053 | Q3 manifest stride/entry geometry, channel counts, duplicate IDs, byte ranges and slab bounds are validated before reads; regression test source added. Atomic publication remains task 0110. |
| 0087 | L2 open now rejects verified MAC mismatches and requires the permanent-table endpoint IPv4 address on its named interface; non-root MAC-unavailable behavior remains task 0112. |
| 0090 | `PrefillExpertBatchBuffers.update(plan:)` now throws when plan arrays exceed buffer capacities; callers use `try`; regression test added. |
| 0091 | Ticket-buffer notification callback now strongly retains its MTLBuffer via an uncheck-Sendable holder. |
| 0102 | Q3 batch input/route count validation now runs before the Q3 fast branch. |
| 0103 | L2 speculative prefetch harvest reads the probe from the slot where it is stored (8). |
| 0106 | Public QSA entry points now guard positions against `maxSeqLen`. |
| 0117 | IP probe closes the TCP socket on bind failure. |
| 0118 | IP probe checks poll revents and uses a nonblocking TCP listener. |
| 0069 | Full-vocabulary lm_head logits use a correctly sized local buffer when the shared scratch is too small. |
| 0093 | QSA checkpoints capture row strides, bound-check raw/pooled reads and restore with captured strides. |
| 0099 | Short/zero L2 BPF writes are rejected instead of reported as success. |
| 0100 | `SwiftL2Frame` encode now rejects nonzero reserved values, matching decode. |
| 0114 | Saturation receiver requires the finish frame before reporting success. |
| 0116 | IPv4 probe mode verifies the IPv4 header checksum. |
| 0061 | Standalone C++ tools validate rank/experts/start-index/spec geometry; every LZMesh slice is round-trip verified. |
| 0062 | `patch_promoted_bf16.py` rejects --output resolving to --package; atomic staging remains task 0131. |
| 0101 | LM-head embedding/final-decision paths reject vocabulary sizes above 248,320. |
| 0109 | Reference capture fsyncs the parent directory after the final rename. |
| 0113 | Saturation receiver writes --file and the runner compares sender/receiver hashes. |
| 0115 | L2 probe server acknowledges the jumbo frame and the client waits for that ack. |
| 0096 | BPF record parser validates header/captured/aligned lengths and terminates on malformed input. |
| 0119 | Prefill Q4 expert tests use deterministic nonzero weights, scales and biases. |
| 0127 | Capture tensor test reaches the tensor parser and asserts the invalidTensor error. |
| 0130 | PLE test computes expected normalization independently over all channels. |

### Tests edited or added as source (NEVER EXECUTED)

- `Tests/RuntimeTests/OpenAIServiceTransportTests.swift`: client-reset-before-request acceptance test.
- `Tests/RuntimeTests/DistributedBackendAttentionTests.swift`: separate baseline buffers and GPU-vs-baseline assertions.
- `Tests/TransportTests/ThunderboltDiscoveryTests.swift`: missing-destination route rejection.
- `tools/tests/test_prepare_qwen38_checksums.py`: shard path-component rejection cases.
- `Tests/MetalBackendTests/PrefillGEMMTests.swift`: expert-batch capacity overflow rejection test.

The expected before/after outcomes above are reasoned predictions, not observed results. No modified code was compiled or run. The two tests added in the latest local commit are `Tests/RuntimeTests/ExpertQ3StoreTests.swift` and the invalid-sidecar case in `Tests/RuntimeTests/LZMESHSelectionTests.swift`.

## 4. Remaining gaps and limitations

- All 308 active first-party source/config files are reviewed (288 complete, 0 partial, 0 not reviewed in the earlier checkpoint; the follow-up test/probe review closed the remaining 17 files). Remaining gaps are documentation prose, legacy archive, vendored implementation, benchmark data/media and a few auxiliary metadata files, as catalogued in `AUDIT/coverage.md`.
- Documentation, legacy archive, vendored implementation, benchmark data and binary media were not line-by-line reviewed.
- All runtime behavior, effective compiler/linter enforcement, Metal/ANE behavior, BPF/kernel behavior, concurrency, filesystem races, crash consistency and performance remain unverified.
- The static corrections themselves have no build/test evidence; cold diff review reduces but does not eliminate compile or logic risk.

## 5. Required verification before release (owner-run, separately authorized)

1. Reconcile/fetch `main` and resolve the untracked `start-ttdd.sh` ownership before publishing any audit commit; do not force-push or merge from this branch.
2. Run the Swift build (Debug/Release), full test suites, strict SwiftLint/swift-format, strict C99 compilation and sanitizers, Python/Ruff tests, and the existing Semgrep/OSV/gitleaks baselines.
3. Exercise the corrected HTTP/SSE disconnect paths, invalid host/CLI parsing, pipeline prompt length limits, QSA batch binding, speculative-router high-layer chunks, route validation and prepare-snapshot path rejection.
4. Reproduce and fix the three open S1 items (0049–0051) with frozen-parity and Metal-validation tests; resolve owner items 0056/0079/0112, open S2 0110/0111 and legacy advisory 0009.
5. Re-review every static correction after compilation and with targeted integration tests; update the ledger statuses and GitHub wiki/tracker only after those are green.

## 6. Conclusion

**STATIC REVIEW INCOMPLETE.** The active source tree was substantially reviewed and 40 static corrections were made; all active source/test files were reviewed, but documentation/legacy/vendor gaps remain and 45 findings are still open (including three open S1 items and one owner-action S1 item). **Release readiness is NOT VERIFIED.** Static evidence alone does not establish successful builds, passing tests, zero vulnerabilities, runtime correctness or safe deployment.

**NO APPLICATION, BUILD OR TEST EXECUTION PERFORMED.**
