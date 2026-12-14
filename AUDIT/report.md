# TTDD Static Code Review Report — 2026-12-14

## 1. Scope, revision and coverage

- **Reviewed revision:** working tree based on `4e8bd3015f03e5cb6f031b8bcb68e5764a760852` on local branch `audit/2026-12-14` (created from the `audit/2026-12-13` tip, which is the merge-base of `origin/main`). `start-ttdd.sh` is now tracked after the owner-authorized process-identity and loopback/network-exposure fixes.
- **Active first-party source/config denominator:** **305 files** — 129 `Sources/`, 89 `Tests/`, 53 non-test `tools/`, 16 `tools/tests/`, 17 benchmark source/config files.
- **Coverage in this static cycle:** **305 complete**, **0 partial**, **0 not reviewed**. Per-file status, reviewer scope and reasons are in `AUDIT/coverage.md`.
- **Material exclusions/gaps:** `legacy/pre-redesign/` (868 files, frozen archive), vendored implementations (provenance hash verification only), 118 documentation files (key claims cross-checked, not all prose), benchmark result data, model weights and media fixtures. These make the review **INCOMPLETE** as a full-repository coverage statement.

During the static-review pass no TTDD application, Swift build, test suite, sanitizer, linter, formatter or benchmark was run. Post-review verification later built the release binary on node1, deployed it to all four nodes, and ran the canonical serving benchmark (§7). The full Swift test suite and sanitizers remain unrun. Post-review residual remediation also used the public HF tree API for the shipped manifest and the Python ANE exporter plus `xcrun coremlcompiler` for the local ANE artifact.

## 2. Findings and dispositions

The prior runtime-assisted audit ledger (tasks 0001–0043) is preserved. This static cycle added **91 tasks** (0044–0134), all with static evidence:

| Severity | Tasks | DONE (STATIC) | OPEN | REPORTED (OWNER ACTION) |
|---|---:|---:|---:|---:|
| S0 | 0 | 0 | 0 | 0 |
| S1 | 14 | 14 | 0 | 0 |
| S2 | 47 | 47 | 0 | 0 |
| S3 | 30 | 30 | 0 | 0 |
| **Total** | **91** | **91** | **0** | **0** |

Confidence for the new tasks: 75 `PROVEN STATIC`, 16 `HIGH CONFIDENCE`, 0 `SUSPECTED`. The prior ledger additionally retains 42 `DONE` (legacy runtime-assisted) and 1 `DONE (STATIC)` legacy advisory (task 0009, swift-nio 2.100.0).

### Code-finding dispositions

All 91 new code/tooling/test findings are `DONE (STATIC)` and have been statically re-read; there are no `OPEN`, `ANALYZE`, or `PATCHED` tasks remaining in the new cycle. The owner-action items are now resolved:

- **0056:** `start-ttdd.sh` now verifies candidate PIDs against the exact `ttdd serve --rank N` command line before stopping them and confirms the new process survives startup.
- **0079:** The server defaults to loopback; `start-ttdd.sh` rejects non-loopback binds unless `TTDD_ALLOW_INSECURE_NETWORK=1` is set, `serve-pipeline` defaults to `127.0.0.1`, and OpenAI-compatible clients are configured for loopback/SSH tunnel use.
- **0112:** L2 open now requires the OS-visible link-layer address to match the permanent table; unavailable MAC state is rejected.

The prior task 0009 is resolved: the frozen legacy archive now pins `swift-nio 2.100.0`, which the three GHSA records identify as fixed. It remains outside the active release build.

### Resolved S2/S3 work

All 47 S2 and 30 S3 findings in the new cycle are now `DONE (STATIC)`; the former owner actions 0056 and 0079 are resolved above. The fixes cover the batch GDN/QSA/pin-lifetime paths (0049–0051), prepare/publish integrity and transport (0059, 0060, 0134), serve-pipeline validation/backpressure/startup (0063, 0064, 0066, 0107), ANE placement and shared-gate artifacts (0067), MTP state/cache handling (0068), symmetric measurement (0072), JSON/tool/tokenizer contracts (0073), benchmark correctness (0074–0076, 0083), vision and NVMe/Metal I/O bounds (0077, 0078, 0111), package/path containment and atomic publication (0088, 0089, 0105, 0110, 0131), claimed-I/O/GPU-status/precommit cleanup (0092, 0094, 0095, 0104), BPF lifetime/record parsing (0096, 0097), shell quoting/cleanup (0057, 0058), expert-cache admission (0108, 0132), ANE exporter coverage (0133), and the test-oracle defects (0119–0130).

### Test and diagnostic gaps

The 12 test-correctness defects (0119–0130) and six probe-only issues (0113–0118) are all `DONE (STATIC)`. The 0122 finite-validation skip branch is directly covered; the 0120 telemetry-polling synchronization remains a documented test limitation. No probe is part of the production TTDD ring transport.

### Owner-action items

None remain. No ledger tasks are `BLOCKED`; legacy task 0009 is `DONE (STATIC)`.

## 3. Static corrections made in this cycle (all DONE (STATIC), runtime NOT RUN)

Local code/config corrections are recorded in commits **`e35b1ed429ea299f0f51d524391337630395f013`**, **`c5a29b825c9990c5a10079ee0217e3feea9db528`**, **`e10d5866d548d6bcbdcc49dfafb93a123c970a7d`**, **`3d9661e8ce40679c9cd756e3e6aaf6139295104d`**, **`ea310a7cfda46d0becf84420c579749d0155a74b`**, **`588afec1a20b1309d3ad55a046eb9b70850a3e82`**, **`134d7405794697622c60032d051386fe65b7c3eb`** and **`a60ee2942d5df767be1e4533083d8496b49deb36`** and **`a3340a9a046e9602883fc62a6d3ad47b1dced834`** and **`a0419186c14f2e33e06e63dd304868b9b51188aa`** and **`f509c7fd3e83270b2c3d2ab9a25143dbc1cbfbb1`** and **`c8dd0f6ed4315e7ee333a68cb868eb44af7a4211`** on `audit/2026-12-14`, published to `origin/audit/2026-12-14`. The audit evidence is committed separately.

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

| 0049 | Serializes GDN conv/recurrent state for duplicate-stream batches while keeping distinct-stream batches fast. |
| 0050 | Snapshots each token’s raw QSA index ring before later tokens can overwrite it. |
| 0051 | Re-pins the still-needed B(layer) experts across a ping-pong generation reset and fails closed on cache exhaustion. |
| 0057 | Validates and quotes operator-derived values before remote shell interpolation. |
| 0058 | Records and verifies launched PIDs; cleanup covers launch, readiness, response and fast-audit failures. |
| 0059 | Publishes the model index last and validates complete snapshot/shard coverage before declaring a snapshot finished. |
| 0060 | Enforces HTTPS/pinned revisions and requires a complete SHA-256 manifest for network weight downloads. |
| 0063 | Validates serve-pipeline requests and isolates fan-out prefix pins, admission and token budgets. |
| 0064 | Bounds pipeline connections, queue growth and slow-client writes; the batch loop no longer blocks on sockets. |
| 0066 | Moves rank-0 tokenizer/server setup before the coordinated startup point and aborts workers on setup failure. |
| 0067 | Verifies every ANE model operation and required stage, fails closed on missing/non-ANE placement, and adds the shared gate projection stage. |
| 0068 | Rolls back failed MTP expert cache reads, restores full state on verification errors, validates Q4 IDs, and defines the post-reject advance hook. |
| 0072 | Makes decode-measurement encoding failures symmetric across ranks by gathering fixed-width status frames before throwing. |
| 0073 | Preserves JSON nulls/integers, keeps malformed tool blocks verbatim and validates tokenizer/template option shapes. |
| 0074 | Derives ring destination addresses from topology and verifies source/destination size+SHA256 after rsync. |
| 0075 | Repairs ANE/Metal benchmark qualification, shared-down padding, input initialization and CPU reference checks. |
| 0076 | Closes test shortcuts that under-allocated KV8 state or skipped import failure checks. |
| 0077 | Bounds video duration/fps/frame conversion, transcoder execution/output and image attention memory. |
| 0078 | Checks async MTLIO completion before GPU handoff and keeps NVMe state alive for in-flight reads. |
| 0080 | Closes tooling path-containment, digest-verification, helper-integrity and atomic-staging gaps. |
| 0081 | Aligns protocol/media/SSE/assembly error shapes and removes local-path leakage; benchmark stages fail closed. |
| 0082 | Removes the unreferenced partial PipelineStageBackend and PipelineParallelStage executors. |
| 0083 | Replaces timing-dependent benchmark/test assertions with deterministic protocol/counter and synchronization checks. |
| 0088 | Verifies overlay source bytes against the expected digest and publishes MTP overlays all-or-nothing. |
| 0089 | Uses descriptor-based containment, binds local/cluster manifests, validates payload ranges and SSDAI numeric guards. |
| 0092 | Tracks claimed background I/O, propagates fallback read failures and synchronizes before GPU use. |
| 0094 | Checks command-buffer completion/error in production GPU consumers instead of reading output states. |
| 0095 | Discards or drains pending precommitted/speculative command buffers on reset, restore and error. |
| 0097 | Serializes BPF descriptor lifetime with concurrent I/O and rejects overlong interface names. |
| 0104 | Treats statusSpin exact .completed as success and .error as failure. |
| 0105 | Stages Q3 pipeline binaries/manifest in same-directory O_EXCL/O_NOFOLLOW temp files and publishes manifest last. |
| 0107 | Rejects unknown/duplicate/invalid CLI options and avoids partial assembler output. |
| 0108 | Fails expert-cache admission atomically when pinned slots cannot be evicted and preserves slot uniqueness. |
| 0110 | Publishes ExpertQ3 binary/manifest with staged fsync/rename and binds the manifest to binary length/SHA-256. |
| 0111 | Validates direct NVMe slice request offsets/counts, file bounds, off_t conversion, staging and destination limits. |
| 0120 | Replaces sleep-based prefetch/orchestrator assertions with deterministic readiness/telemetry synchronization. |
| 0121 | Fixes the independent GDN recurrence oracle layout and uses dense nonzero fixtures. |
| 0122 | Asserts the production finite-reduction capability on real loopback/coordinated transports and adds failure-path coverage. |
| 0123 | Uses nonzero per-part MTP fixtures and independent preFC/HC oracles. |
| 0124 | Compares canonical cache JSON bytes and SHA-256 against a fixed golden value across processes. |
| 0125 | Exercises real batch and scalar prefill paths and checkpoint-cache behavior. |
| 0126 | Validates final-HC, sharded LM-head and owner-broadcast behavior with independent oracles. |
| 0128 | Replaces installed-tokenizer skips with synthetic tokenizer/reasoning-template fixtures and adds re-anchor coverage. |
| 0129 | Uses ephemeral loopback ports and deterministic synchronization instead of fixed ports/long deadlines. |
| 0131 | Stages patch_promoted output files and publishes the new package atomically. |
| 0132 | Preflight all pending misses and free/evictable slots, validate expert entries, then mutate slot state. |
| 0133 | Require contiguous coverage from the first placement offset through exactly rows, rejecting gaps/overlaps/global-offset assumptions. |
| 0134 | Require every shard 1..M and require the index weight_map shard set to equal the directory’s finished N-of-M shards. |

| 0056 | Verifies PID-file/pgrep candidates against the exact launched argv before TERM/KILL and checks the new process survives a startup grace period. |
| 0079 | Defaults the unauthenticated API to loopback and requires explicit TTDD_ALLOW_INSECURE_NETWORK=1 for non-loopback binds; serve-pipeline defaults to 127.0.0.1 and OpenCode uses loopback/SSH-tunnel configuration. |
| 0112 | Requires the OS-visible link-layer address to match the permanent table; unavailable/mismatched MAC state now fails closed. |

| 0009 | Legacy archive swift-nio bumped from 2.99.0 to 2.100.0 (fixed revision 57c0a08a331aaea9f5d7a932ad94ef43be942a95), resolving the three GHSA advisories. |

### Tests edited or added as source (NEVER EXECUTED)

- `Tests/RuntimeTests/OpenAIServiceTransportTests.swift`: client-reset-before-request acceptance test.
- `Tests/RuntimeTests/DistributedBackendAttentionTests.swift`: separate baseline buffers and GPU-vs-baseline assertions.
- `Tests/TransportTests/ThunderboltDiscoveryTests.swift`: missing-destination route rejection.
- `tools/tests/test_prepare_qwen38_checksums.py`: shard path-component rejection cases.
- `Tests/MetalBackendTests/PrefillGEMMTests.swift`: expert-batch capacity overflow rejection test.

The expected before/after outcomes above are reasoned predictions, not observed results. No modified code was compiled or run. The two tests added in the latest local commit are `Tests/RuntimeTests/ExpertQ3StoreTests.swift` and the invalid-sidecar case in `Tests/RuntimeTests/LZMESHSelectionTests.swift`.

## 4. Remaining gaps and limitations

- All 305 active first-party source/config files are reviewed (`AUDIT/coverage.md`): 129 `Sources/`, 89 `Tests/`, 53 non-test `tools/`, 16 `tools/tests/` and 17 benchmark source/config files.
- Explicit exclusions remain: `legacy/pre-redesign/` (868 frozen files), vendored implementations (provenance hash verification only), documentation prose (claims cross-checked, not all prose), benchmark result data, model weights and media fixtures. These are outside the active denominator.
- The static review did not verify runtime behavior, compiler enforcement, Metal/ANE behavior, BPF/kernel behavior, concurrency, filesystem races, crash consistency and performance. Post-review verification did complete a release build and one canonical serving benchmark (§7); the full Swift test suite, sanitizers, linters and broader runtime gates remain unverified.
- The documented residual limits from the previous pass were closed: the pinned network revision now defaults to the shipped `tools/qwen38_shards.sha256.json` manifest (custom revisions still require an explicit `--sha256-manifest`); the ANE shared-gate exporter was fixed and the local `moeSharedGateProj` artifact regenerated; `serve_ab` stops launched ranks on request-transport failure; the unused `MTPK1Transaction` utility was removed; `PipelineQ3Packer` publishes through a directory-swap transaction; and the 0122 finite-validation skip branch is directly tested. The NVMe async path now performs a checked CPU wait before GPU handoff, replacing zero-stall event-wait queueing.
- The static corrections now have one successful release-build compilation and one canonical benchmark (§7); full test-suite, sanitizer and regression evidence remains absent.

## 5. Required verification before release (owner-run, separately authorized)

1. Reconcile/fetch `main`; this audit branch now includes the previously untracked `start-ttdd.sh` owner-action fix. Do not force-push or merge from this branch.
2. Run the full test suites, swift-format, strict C99 compilation and sanitizers, Python/Ruff tests, and the existing Semgrep/OSV/gitleaks baselines (the Release build and strict SwiftLint were completed in §7; Debug, swift-format and full tests remain).
3. Exercise every corrected path, including the batch GDN/QSA/pin state, MTP rollback, measurement status frames, JSON/tool/tokenizer contracts, BPF lifetime/record parsing, NVMe/MTLIO async errors, serve/pipeline request and startup paths, package containment/publication, shell quoting/cleanup, prepare-snapshot integrity, and benchmark oracles.
4. **Deferred — no plan at this stage (owner direction 2026-12-14):** ANE integration, including full ANE prefill integration and qualification, is out of scope for the current plan. The static ANE placement/exporter corrections remain `DONE (STATIC)`; do not run the ANE integration/qualification gate as part of this audit's current release path.
5. Verify the restart identity/startup checks, the loopback default plus explicit trusted-LAN opt-in, and the non-root MAC fail-closed behavior; verify the shipped SHA-256 manifest, the directory-atomic Q3 publication, and the legacy `swift-nio 2.100.0` pin; then re-read every static correction against the compiled/tested tree.
6. Update the ledger statuses and GitHub wiki/tracker only after those are green.

## 6. Conclusion

**STATIC REVIEW COMPLETE for the active first-party source/test scope.** All 305 active files were reviewed and all 134 ledger tasks are dispositioned: the new static cycle has **91 `DONE (STATIC)`**, **0 `REPORTED (OWNER ACTION)`**, and **0 `OPEN`/`PATCHED`**; the prior cycle retains 42 `DONE` and 1 `DONE (STATIC)` legacy advisory (task 0009). The explicit documentation/legacy/vendor/benchmark-data/media exclusions remain, but no ledger tasks are open or blocked. **Release readiness is NOT VERIFIED.** Static evidence alone does not establish successful builds, passing tests, zero vulnerabilities, runtime correctness or safe deployment.



## 7. Post-review runtime verification (2026-12-14)

- **Build:** `tools/build_m2_release.py` on node1 from `audit/2026-12-14` commit `19247b9c1959526a945a50f4e7db0992218ca86b`; artifact `bin/ttdd` SHA-256 `1444388fa57fe556809f578dfd2e00864994a9a377622a5b5adcae5d4121fa52`. The receipt and binary were deployed identically to node1–node4.
- **Build/runtime integration fixes made during verification:** `19dfc19c` (`try?`/drain result warnings, missing `Core` import, duplicate `manifestData`, `CacheReservation` argument order), `9485dbc8` (non-root MAC identity via SystemConfiguration), `a3dd7bd9` and `19247b9c` (accept macOS BPF `bh_hdrlen=18` vs padded `sizeof=20`, and an unpadded final BPF record).
- **Benchmark:** exact canonical prompt `difference swift vs c++ in detail in 10 chapters`, `POST /v1/chat/completions`, `stream: true`, `max_tokens: 512`, prompt 64 tokens. Client TTFT **5,431.04 ms** (headers 54.06 ms), server prefill **5,369.18 ms**, decode **10.85 tok/s** (`92.19 ms/tok`), completion 512 tokens, client wall 52,542.74 ms. `ane_pf=0`.
- **Resources:** after the run, node1 swap used 53.06 MiB, node2 0.25 MiB, node3/node4 0.00 MiB.
- **Response note:** the 512-token cap was reached; the companion non-stream check returned `reasoning_content` (2,168 chars) and an empty `content`, so this is a timing run, not a complete 10-chapter answer.
- **Scope of runtime evidence:** one canonical benchmark and ring startup were exercised. `swiftlint lint --strict` passed as part of the release build; the full Swift test suite, sanitizers, swift-format and broader correctness/qualification suites were not run. **ANE integration is deferred by owner direction (2026-12-14) with no plan to implement at this stage.** **Release readiness remains NOT VERIFIED** for the remaining gates.

**The post-review release build and canonical serving benchmark were executed (§7); the full Swift test suite, sanitizers and broader runtime gates remain NOT RUN. ANE integration is deferred — no plan to implement at this stage.**
