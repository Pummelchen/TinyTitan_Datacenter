# Main state reconciliation — 2026-12-11

`main` is `e79eb123`. The four commits after `e5db2e44` (2026-12-09/10) shipped with
no documentation, and several long-lived statements in `AGENTS.md` and the wiki no
longer match the source. This page records what the source does today, what is
measured, and what is not.

This is a reconciliation record, not a qualification. **No model run was taken for
it.** Method: source read at `e79eb123`; read-only node probes on 2026-12-11 (binary
SHA-256, build receipt, `df`); no TT/TTDD binary executed on the MacBook.

## 1. The four undocumented commits

| Commit | Date | Change | State |
| --- | --- | --- | --- |
| `fa7fe46c` | 2026-12-09 | GPU sync-mode enum, ticket-buffer rework, activation telemetry, tests | opt-in; **reverted the `99b971ec` default** |
| `39c298d5` | 2026-12-10 | AGX multi-core cache flush before ticket publication, 1 MiB visibility regression | correctness fix |
| `631ab835` | 2026-12-10 | zero-allocation causal profiler, 4-rank residency tracing, offline analyzer | opt-in, unmeasured |
| `e79eb123` | 2026-12-10 | 4-rank cache-policy replay tool, NVMe readiness-wave dispatch, early miss-layer prefetch | opt-in, unmeasured |

`fa7fe46c` and `e79eb123` have empty commit bodies. History was not rewritten; this
page documents them forward.

### 1.1 GPU sync mode — `fa7fe46c` + `39c298d5`

`GPUSyncMode.fromEnvironment()` (`Sources/MetalBackend/MetalContext.swift:12`) now
resolves in this order: `TTDD_STATUS_SPIN=1` → `.statusSpin`; `TTDD_TICKET_SYNC=1` →
`.ticketBuffer`; otherwise `.sharedEvent`. Every construction site uses the
environment default (`MetalContext.init(syncMode: GPUSyncMode = .fromEnvironment())`,
`Sources/MetalBackend/MetalContext.swift:199`), and the default is pinned by
`testEnvironmentSelectionParsesAllModesAndDefaultsToSharedEvent`
(`Tests/MetalBackendTests/TicketBufferSyncTests.swift:7`).

Before `fa7fe46c` the flag was `TTDD_TICKET_SYNC != "0"`, i.e. **default-on**, which
is what `99b971ec` adopted on paired evidence (9.780 vs 9.652 and 9.806 vs 9.765
tok/s, TTFT improved in both). The rework replaced that default with opt-in, so the
adopted default is currently **not in effect**. No measurement justified the flip.

`39c298d5` then fixed a real correctness defect in that path: on unified memory a
shader `atomic_thread_fence(thread_scope_device)` orders across GPU cores but does
not flush multi-core GPU caches to CPU-visible memory before a single-thread store
into `gpuTicketBuffer` is read by the CPU. The fix pairs `encodeSignalEvent` (which
forces the AGX firmware flush) with an `MTLSharedEventListener` release-store, and
adds a 1 MiB multi-core visibility regression that was red on `fa7fe46c` and green
5/5 on node1 (per the commit body).

**Consequence:** the ticket path is now correct but unmeasured. Re-adopting it as
the default requires a fresh paired A/B on the fixed path — it must not be assumed
from the `99b971ec` numbers.

### 1.2 Causal profiler — `631ab835`

`CausalProfiler` (`Sources/Core/CausalProfiler.swift:181`) records preallocated
24-byte binary events and 4-byte per-slot route/residency traces with zero hot-path
allocation. It is enabled only by `TTDD_CAUSAL_PROFILE=1`
(`Sources/Core/CausalProfiler.swift:183`) and allocates nothing when disabled.

| Variable | Meaning |
| --- | --- |
| `TTDD_CAUSAL_PROFILE=1` | enable the profiler (default off) |
| `TTDD_CAUSAL_MAX_EVENTS` | event capacity, minimum 65,536 |
| `TTDD_CAUSAL_OUT_DIR` | output directory, default `benchmark-results/causal-profile` |
| `TTDD_CAUSAL_TAG` | output tag, default `causal` |

Serialization is wired in `Sources/CLI/ServeCommand.swift:627`. The offline
critical-path and residency-divergence analyzer is `tools/analyze_causal_profile.py`.
No physical run using this profiler is recorded anywhere in the repository.

### 1.3 Cache-policy replay, miss wave, early miss prefetch — `e79eb123`

`tools/replay_cache_policies.py` replays captured 4-rank `.routes.bin` traces offline
under one identical per-node byte budget across five policy families
(`independent_dual_lru_lfu`, `independent_dual_pure_lru`,
`rotation_class_4pool_synchronized`, `cluster_wide_cost_aware_dual`,
`layer_aware_rotation_synchronized`) and reports misses, miss MiB, partially resident
slots, miss-containing layers, and the critical-path per-layer max rank miss bytes.
It is an offline model, not a cluster measurement, and no result is recorded.

Two new runtime switches are **opt-in and default-off**
(`Sources/Runtime/DistributedBackend.swift:237`):

| Variable | Effect |
| --- | --- |
| `TTDD_MISS_WAVE=1` | readiness-driven two-wave dispatch of missing-expert reads |
| `TTDD_MISS_EARLY_PF=1` | harvest the L+1 speculative router probe early while layer L waits on NVMe |

Predictive prefetch was previously measured and rejected (M5-2: 17,484 predictions,
0 scheduled reads, slower in both pairs). These two switches therefore need the same
paired-A/B bar before any adoption, and they must not be described as adopted.

For reference, the production cache is an `O(1)` intrusive doubly-linked LRU with a
2-bit Clock-LFU shield (`Sources/Runtime/GlobalExpertCache.swift:108`); the shield is
default-on and `TTDD_LFU_SHIELD=0` opts out (`Sources/Runtime/GlobalExpertCache.swift:130`).

## 2. Contradictions corrected on 2026-12-11

| Statement | Source truth | Corrected in |
| --- | --- | --- |
| "ticket-buffer sync is default-on" | opt-in; default is `.sharedEvent` | `AGENTS.md`, wiki Home / Project-Tracker / News |
| "deployed executable is `e0782185…`" (tracker) or `9676ca14` (wiki Testbed) | all four nodes run `b2edbe08…`, receipt commit `e79eb123` | wiki Project-Tracker / Testbed |
| "production uses TB4Net UDP channels" (wiki Architecture, Glossary) | raw L2, BPF, EtherType `0x88B5`, no TCP/UDP on the ring | wiki Architecture / Glossary |
| "HC-down alone uses the owner-approved Metal exemption" (wiki Architecture) | all narrow exemptions approved 2026-12-04 | wiki Architecture |
| "MTP execution and qualification remain open" (wiki Glossary, Target-Models) | MTP is dropped | wiki Glossary / Target-Models |
| "vision/audio towers out of scope" (wiki Target-Models) | vision input implemented and qualified 75/75 | wiki Target-Models |
| "current K=0 ledger is 2.392 tok/s" (docs index, wiki Target-Models) | historical baseline; current qualified single-stream result is 11.31–11.37 tok/s | `docs/redesign/README.md`, wiki Target-Models |
| "cache is LRU/S3-FIFO" (wiki Glossary) | LRU + 2-bit Clock-LFU shield | wiki Glossary |

## 3. Verified current state (2026-12-11 probes)

**Deployed binary.** All four nodes now carry `~/Downloads/TTDD/bin/ttdd` SHA-256
`3825eb500dacc544323e20351f7bb66523fe9ef77b266487533c1c7d6e9bae18`, 15,590,312
bytes, receipt commit `a7b6bcc8`, built on node1 in release with
`-O -target-cpu apple-m2 -warnings-as-errors` and C/C++ `-O2 -mcpu=apple-m2`. It
passes the frozen gate on all four ranks with LZMESH active and was used for the
2026-12-11 A/B sequence. The previous deployment
(`b2edbe08…`, receipt `e79eb123`) is preserved on every node as
`bin/ttdd-e79eb123`. Campaign binaries such as `ttdd-bpf-spin-default` remain
node-local under `.runtime/verify-tb4net-reliability/`.

Other binaries in `bin/` on every node: `ttdd-bench` (`0037bf02…`, the ticket-sync-on
build), `ttdd-dual-bcb0` (`ac778443…`), `ttdd-lzmesh-po` (`7be7b16e…`), and `ttdd-pp`,
which currently hashes identically to `ttdd-dual-bcb0` (`ac778443…`) — the Plan V4
artifact documented as `0a8a8fc1…` is **not** the file at `bin/ttdd-pp`.

**Cache-capacity defaults.** Dual-stride is default-on
(`Sources/CLI/ProductionRuntime.swift:49`). Budget slots resolve through
`SlicedExpertLayout.dualPoolCapacities` (`Sources/Package/Ownership.swift:53`) with
`544 KiB` / `816 KiB` strides (`Sources/Package/Ownership.swift:35`):

| Setting | Budget | Resolved dual-stride slots |
| --- | ---: | ---: |
| `ttdd run` default (`Sources/CLI/RunModelCommand.swift:65`) | 2,880 | 3,456 |
| qualified ceiling / campaign | 3,392 | 4,070 |
| `ttdd serve` default (`Sources/CLI/ServeCommand.swift:22`) | 3,700 | 4,440 |

Neither CLI default equals the qualified 3,392 budget. `ttdd serve` at its default
therefore runs **above** the qualified ceiling and below the rejected 3,648/3,769
budgets; that is an untested configuration, not a regression.

**Node disk.** Free space on `/System/Volumes/Data` is 36 GiB on `node1` and 46 GiB on
`node2`–`node4`, with `lzmesh/` and `lzmesh-raw/` sidecars present on all four nodes.

## 4. Measured since this page was written

See [post-LZMESH experiments](2026-12-11-post-lzmesh-experiments.md) for the full
tables.

- Ticket-buffer sync on the cache-flush-fixed path: **slower in 4/4 pairs**
  (+2.24 to +7.16 ms/token) — stays opt-in.
- `TTDD_MISS_WAVE`: mixed, and the clean confirmation lost (+1.56 ms/token) —
  rejected.
- `TTDD_MISS_EARLY_PF`: clean re-test on `3825eb50…` gave +0.09 and −4.40
  ms/token with a 4.28 ms control spread — **rejected**, no reproducible win.
- Prefill LZMESH default-on: frozen gate exact, and on beat off in both pairs
  (−67.5/−70.8 ms prefill, −0.87/−3.76 ms/token).
- Causal profiler overhead: below the control spread; kept as a diagnostic.

Still unmeasured: any `tools/replay_cache_policies.py` verdict, `ttdd serve` at
its 3,700 default budget, and 32K qualification of the deployed binary.

## 5. Open decisions

1. **Closed:** ticket-buffer sync stays opt-in — measured slower in 4/4 pairs on
   the fixed path. Prefill LZMESH is now the default expert path
   (`TTDD_EXPERT_LZMESH=0` opts out).
2. Decide whether the two uncommitted experiments preserved in `stash@{0}`
   (`pre-ttwd-dirty-worktree-backup-aaf813b1`: a `TTDD_ROUTER_TICKET_BUF` wait path and
   an `hc_grouped_rms_norm_mean4_fp16` kernel, neither present on `main`) are ported
   or discarded. The stash is intentionally left untouched.
3. Reconcile the `ttdd run` / `ttdd serve` cache-capacity defaults with the qualified
   3,392 budget.
4. Restore or retire `bin/ttdd-pp` as the documented Plan V4 artifact.
5. Re-measure at 32K before any further performance claim; the deployed binary
   has only been measured at the 128-token campaign workload.
6. **Closed:** `tools/replay_cache_policies.py` ran on the captured 4-rank trace.
   No policy beats the current production cache — the best alternative trims the
   critical path by 0.45 %, far below run-to-run noise. The causal analyzer also
   shows partial residency is only 0.35 %, so synchronising residency cannot pay.
   See [post-LZMESH experiments](2026-12-11-post-lzmesh-experiments.md) §6.

## 6. Credential hygiene

The node sudo password was committed in plaintext in
`docs/redesign/2026-12-04-handover-prompt.md`. It has been replaced with a pointer to
the local, gitignored operator runbooks. **The old value remains in git history** and
must be rotated on all four nodes.
