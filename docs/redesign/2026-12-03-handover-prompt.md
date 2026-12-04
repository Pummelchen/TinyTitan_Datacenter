# TTDD — continuation handover (2026-12-03)

You are taking over TinyTitan Datacenter (TTDD) work in
`/Users/andreborchert/Downloads/TinyTitan_Datacenter` (branch `main`,
HEAD `77fb842e`, pushed and clean). Sister reference repo cloned at
`/Users/andreborchert/Downloads/TinyTitan`.

## Read these FIRST, in this order (they are authoritative and current)
1. `AGENTS.md` — hard project rules. Non-negotiable: MacBook is for
   editing/building/packing/conversion ONLY — never run TT/TTDD test,
   inference, capture or benchmark binaries on it; everything executes on
   `node1`–`node4` under `~/Downloads/TTDD`. TB4Net is the only transport.
   `README.md` is human-owned — never edit it (report staleness instead).
   Never present proposed work as implemented or measured.
2. `docs/redesign/2026-12-02-current-status.md` — the status ledger,
   including the new "Ring kill-hygiene" section at the end.
3. The GitHub wiki `Project-Tracker.md` (local clone
   `/Users/andreborchert/Downloads/TinyTitan_Datacenter.wiki`, branch
   **master**) — milestones, active diagnostics, next execution sequence.
4. `docs/redesign/2026-12-03-ane-integration-plan.md` — approved-shape M5-4
   plan (design only, not implemented).

## Standing owner workflow
- Number the task list, then execute: code → test (on nodes) → audit →
  document → update tracker → commit to `main` → push → sync wiki.
  Commit+push each finding as it lands; one consolidated edit batch per
  topic, no piecemeal churn.
- Measurements, never assurances: any perf/parity claim needs a real
  on-node artifact under `benchmark/results/<date>/` and a matching receipt
  (`tools/build_m2_release.py` needs a clean tree). Never loosen a gate or
  silently edit a test to reach green.
- Nodes: `ssh node1..node4` (root, key auth configured; they may be
  offline). VPS `root@91.99.176.243`: work in /var only, never delete,
  it is production. If a credential is needed and unavailable, ask the
  owner.

## What is already DONE (verify, don't redo)
- Token-3 decode regression fixed (`eba753fa`), exact 5/5 frozen-reference
  gate passing (`gate-final-9676`), deployed exe `9676ca14` on all nodes;
  445 behavioral tests green on the fixed tree.
- MTP pre-FC divergence attributed (`3a81a5e8`): TTDD fusion is faithful to
  BF16 source weights; the reduced TT sidecar is deviant. Stop chasing it.
- Ring "deadlock" root-caused (`d0144e9d`/`77fb842e`): NOT a protocol bug —
  it is stale ring state after hard-killing ranks (post-abort reconnect
  resets seq to 1). RULE: never `pkill ttdd` mid-run; let the whole-run
  watchdog complete; run pre-flight before distributed work. Debug aid:
  `TTDD_RING_TRACE=1` (`e1c36c10`).
- ANE M5-4 groundwork: HC-down → Metal by owner decision (`c9ef0455`);
  15 dense stages qualified; `moeSharedUp` qualified 0 mismatches on node4;
  artifact index (`14fe46c7`), fail-closed backend registry hook + tests
  (`988d3483`), shared-expert export/qualify (`67de2fab` + `e7b861e7`),
  nonlinear probe graphs (`ad76b370`, not yet run on a node).

## Immediate queue (do in this order)
1. **K=0 ledger rerun**: `tools/throughput_ledger.sh bin/ttdd <tag> 64`
   — expect ~4 min now; publish tok/s + MiB/node + zero-swap into the
   status doc and wiki (retire the pre-fix 2.789 figure only with this
   measurement). Note: interim datapoint already exists (1.886 tok/s at
   256-token context, warmup 0 — not the final ledger).
2. **Warm K=1 MTP acceptance**: same 256-token prompt, `--mtp-k 1`,
   extract `mtpProposed`/`mtpAccepted`/`decodeTokensPerSecond` from the
   rank JSONs. This is the dominant lever toward 20 tok/s. If acceptance
   is still ~0, attribute further with the field-dump tooling
   (`--dump-mtp-draft-fields`, `tools/tt-mtp-capture/compare_draft_fields.py`).
3. **Optimization program toward ≥20 tok/s**: paired A/Bs on the fixed
   binary for the known overhead sites (gdn.fused, hc.write_read_router,
   moe.routed_overlapped, experts.load; GPU CB sync, NVMe overlap, ring
   stall attribution). Keep only changes with reproducible paired wins,
   invariant outputs, zero-swap.
4. **M5-4 ANE integration** per the plan doc: run the staged node
   qualification (node4 `qualification/ane-prefill-shared/` has the
   qualifier + `moeSharedUp/Down` models; `moeSharedDown` placement failure
   needs either whole-expert assembly — all four rank mirrors exist in
   `models/qwen38-flash-next-hybrid/node1..4` — or an owner exemption);
   nonlinear placement probes on a node; then hot-path interception at the
   three fused command buffers (plan doc lists line anchors) behind the
   fail-closed registry hook; then 32K parity/perf/zero-swap gates and the
   final sustained 32K ≥20 tok/s release qualification.
5. Keep reporting (never editing) the stale `README.md` status line.

## Environment quirks worth knowing
- coremltools venv: `/Users/andreborchert/.venvs/coreml-py311/bin/python3`.
- Nodes have no numpy/coremltools; use pure-python or run exports on the
  MacBook (conversion is allowed there).
- `scp -R` fails on directories; use `tar cf - dir | ssh node 'tar xf -'`
  (mind --strip-components). Node timezone is UTC+7.
- Release builds of the ad-hoc qualifier follow the command block in
  `docs/redesign/2026-12-02-ane-prefill.md` (include the legacy file for
  the shared error enum until it is retired during integration).
- Wiki default branch is `master`, not `main`.
- Long runs: caffeinate + redirect + background execution; detached chains
  die silently without a log.

The owner's persistent goal is: complete all milestones, then optimize TTDD
to a sustained ≥20 decode tok/s on the four nodes. Do not declare anything
complete without on-node evidence.

## Resume addendum (2026-12-04, parked mid-pipeline)

State at park: hardened binary `b6c8f12b…` (receipt commit `404faa53`) deployed
to all four nodes as `bin/ttdd` (old `9676ca14` kept as `bin/ttdd-9676`); the
chain script `.runtime/agents/cache-capacity-ab/chain_gate_then_ab.sh`
(background task) waits for straggler drain → frozen gate
(`gate-404faa53`) → full 7-run cache-capacity A/B
(`EXP=cache-capacity-ab-b6c8-1796356876`, summaries
`.runtime/agents/cache-capacity-ab/run-summaries-b6c8.jsonl`, results under
`benchmark/results/2026-12-04/`). On completion:

0. STATUS 2026-12-04 ~04:20Z: the hardened-binary rerun is LIVE under
   `EXP=cache-capacity-ab-b6c8-1796356876` (script
   `experiment_b6c8_full.sh`, log `orchestration-b6c8-runs27.log`,
   summaries `run-summaries-b6c8.jsonl`). Runs 1 (A, 2.334 tok/s) and 2
   (B, 2.292 tok/s) are VALIDATED; runs 3-7 launch automatically from the
   running background chain (internet probe now retries 4x). If the chain
   died, rerun `.runtime/agents/cache-capacity-ab/experiment_b6c8_full.sh`
   (it refuses stale outputs, so remove nothing; completed runs skip via
   the SPECS list - adjust SPECS to the first incomplete run).
1. `python3 .runtime/agents/cache-capacity-ab/enrich_summaries.py` — NOTE: it
   currently targets the OLD run-summaries.jsonl; repoint `SUMMARIES` to
   `run-summaries-b6c8.jsonl` (adds attested binarySha256/binaryCommit/
   windowStepsRequested to each line).
2. `python3 tools/analyze_cache_capacity_ab.py
   .runtime/agents/cache-capacity-ab/run-summaries-b6c8.jsonl` — wins requires
   all three B−A deltas positive, mean > max(0.119414, fresh spans), and
   experts.load improving in every pair; else inconclusive/loses.
3. Write report md + JSON under `benchmark/results/2026-12-04/`, commit, push,
   update wiki tracker + News.
4. Then run `.runtime/agents/mtp-k1-trace/run_k1_trace.sh` (staged): K=1
   ring-trace attribution of the ~1 s/verify-step non-GPU overhead documented
   in the current-status MTP decomposition section (`4cf0aa42`).
5. Remaining M5-4: routed gate/up interception, shared composed path, 32K
   gates; then release qualification (fresh receipt, sustained 32K ≥20 tok/s,
   ≤5,120 MiB/node, zero swap).
