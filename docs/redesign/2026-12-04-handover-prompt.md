# TTDD handover — 2026-12-04 (post 20 tok/s hunt)

> **Superseded (2026-12-11):** the state in sections 2 and 7 is historical. Read
> [the main state reconciliation](2026-12-11-main-state-reconciliation.md) for current
> defaults, the deployed binary, and open decisions. The hard rules in section 1 still
> apply.

You are taking over TinyTitan Datacenter (TTDD) in
`/Users/andreborchert/Downloads/TinyTitan_Datacenter` (branch `main`).
The sister single-Mac project is `/Users/andreborchert/Downloads/TinyTitan`.
Read this first, then the documents it names. Everything here is measured on the
four physical nodes unless labelled a spec value.

## 1. Hard rules (from AGENTS.md)

- **MacBook is for editing, packing, conversion and building only.** Never run
  TT/TTDD test, inference, capture or benchmark binaries on it. All model work
  runs on `node1`–`node4` under `~/Downloads/TTDD`.
- `README.md` is human-owned; never edit it (report staleness instead).
- TB4Net is the only ring transport. No TCP/UDP on the ring (TCP only for model
  download). No Wi-Fi/LAN/USB fallback.
- Exact reference parity, tolerance and placement rules: do not change
  tolerances, use CPU compute, or enable ANE in decode/MTP.
- Every node path must stay under `~/Downloads/TTDD`.
- Never `pkill` ranks mid-run. Let the whole-run watchdog abort, then run the
  preflight (`tools/reference_gate.sh` does preflight and the frozen gate).
- Commit completed, tested scopes to `main`, then sync the wiki (separate repo,
  branch `master`). Do not create release tags.

## 2. Current state (authoritative)

- `main` = `d9c3bda4` (plus this handover commit). Working tree clean.
- Wiki `master` = `d98ccb2`, clean and in sync.
- Deployed release: **`e0782185…`** (receipt commit `a036d869`) at
  `~/Downloads/TTDD/bin/ttdd` on all four nodes; `bin/ttdd.build-receipt.json`
  matches. Older builds retained: `bin/ttdd-l2-02be`, `bin/ttdd-l2-fc9d`,
  `bin/ttdd-l2-44cae8`, `bin/ttdd-udp-b6c8`, `bin/ttdd-9676`,
  `bin/ttdd-eba753fa`.
- Decode: **3.433 warmup-excluded tok/s** at 2,880 expert-cache slots,
  **4,584 MiB/node**, **0 B swap**, 47/47 window, exact frozen 64-token
  output, exact 5/5 reference gate.
- Target: **≥20 decode tok/s**. Not met; gap 5.8×.
- Nodes are currently up and idle. Verify before any run: console root,
  `en1` default route, zero swap, no stray `ttdd`, BPF accessible, fans manual
  4000 rpm, full TB ring.

## 3. Read these next, in order

1. `AGENTS.md` — hard rules.
2. `docs/redesign/2026-12-04-20tok-hunt.md` — **the consolidated campaign
   record**: verified gains, every rejected experiment with numbers, per-layer
   budget, remaining decisions.
3. `docs/redesign/2026-12-04-current-status.md` — note: the dated status page
   lags; use the hunt doc + this handover for the current state.
4. `docs/redesign/2026-12-04-ttdd-vs-tt-gap.md` — why four M2s lose to one M3
   and the ranked path.
5. `docs/redesign/2026-12-04-capability-inventory.md` — per-component budgets.
6. Wiki `Project-Tracker.md` (local clone
   `/Users/andreborchert/Downloads/TinyTitan_Datacenter/wiki`, branch `master`).

## 4. What is verified and must not be regressed

- Raw L2 ring: BPF, EtherType `0x88B5`, hardcoded per-USB-C-port NIC MACs,
  START+DATA pipelined, DONE integrity, deadline-bounded START retry. UDP
  adapter and UDP bulk shim removed. L2 collective ~0.44 ms p50.
- Cache 2,880 slots (adopted through three strict paired A/Bs:
  2,240→2,560 +0.279, 2,560→2,720 +0.247, 2,720→2,880 +0.094 tok/s; every pair
  also improved `experts.load`, exact output, zero swap).
- Decode-only telemetry: `stepDurationsSeconds`, `gpuProfile`
  (`TTDD_GPU_PROFILE=1`), `cacheHits`/`cacheMisses`/`cacheMissBytes`,
  prefetch counters.
- Cumulative gain from the UDP baseline: 2.427 → 3.433 tok/s (+41.5%).

## 5. Measured floors (why 20 tok/s is hard)

Per token: expert NVMe 74 ms, two ring phases 76–81 ms in situ, GPU 98 ms,
host waits 67 ms. Per layer (48): I/O 1.546 ms, two rings ~1.60 ms, GPU ~2.04,
host ~1.40. Budgets: 1.042 ms/layer at 20 tok/s, 2.083 at 10 tok/s. The layer
chain is attention → ring → router → expert I/O → MoE → ring; I/O cannot overlap
either ring because routing depends on the first ring. Cache hit rate is 72.9%
(22,034/8,206), ~89 MB/node/token; ~82% hits would be needed to fit 50 ms of
I/O, beyond 4.58 GB cache under the 5.12 GB cap. Per-rank I/O skew is 0.6%;
per-rank ring times are equal, so the tail is transport/scheduling, not a
straggler.

## 6. Rejected experiments (do not repeat without a new idea)

Raw numbers are in `docs/redesign/2026-12-04-20tok-hunt.md` and
`benchmark/results/2026-12-04/`.

- Ring wakeups: mutex spin 843–917 µs; atomic spin 840–915 µs (p95 3.6 ms);
  QoS no gain; `MTLSharedEvent` waits save only 19 µs/CB.
- Expert I/O: contiguous split/async MoE 3.402 vs 3.433; four MTLIO command
  buffers 3.211; lossless Q4 compression 1.080× (zstd-19) / 1.003× (lz4).
- QSA: parallel indexer no gain; two-pass sparse attention 5.0–5.7 tok/s but
  **parity failed at token 2**; QSA CB merge 3.259 vs 3.433.
- HC SiLU epilogue fusion: exact, 3.369 vs 3.433.
- Cache: 3,200 slots loses; frequency/aging improved loads but not tok/s in
  every pair.
- MTP: K=1 on L2 1.395 tok/s (20/42), below K=0; TT streaming evidence says it
  does not help. **Dropped — do not pursue.**

## 7. Build, deploy, validate

```bash
# 1. Build a receipted release (requires a clean tree)
python3 tools/build_m2_release.py
# prints artifact sha256 and writes bin/ttdd + bin/ttdd.build-receipt.json

# 2. Deploy to the four nodes (passwordless key auth; the node sudo password lives only
#    in the local, gitignored operator runbooks — never commit it)
for h in node1 node2 node3 node4; do
  ssh $h 'cd ~/Downloads/TTDD/bin && cp -f ttdd ttdd-prev'
  scp -q bin/ttdd $h:~/Downloads/TTDD/bin/ttdd.new
  scp -q bin/ttdd.build-receipt.json $h:~/Downloads/TTDD/bin/ttdd.build-receipt.json.new
  ssh $h 'cd ~/Downloads/TTDD/bin && cp -f ttdd.new ttdd && rm -f ttdd.new \
    && cp -f ttdd.build-receipt.json.new ttdd.build-receipt.json \
    && rm -f ttdd.build-receipt.json.new'
done
# IMPORTANT: a freshly scp'd Mach-O can be SIGKILLed by macOS attributes.
# The `cp -f ttdd.new ttdd` above is the workaround; verify with `bin/ttdd info`.

# 3. BPF access is not persistent across reboot (dedicated nodes):
for h in node1 node2 node3 node4; do
  # sudo prompts for the node password; take it from the local operator runbook.
  ssh $h 'sudo -S -p "" sh -c "chmod 666 /dev/bpf*"'
done

# 4. Frozen reference gate + exact 64-token ledger
tools/reference_gate.sh bin/ttdd <tag>          # exact [3709,5513,4961,328,248044]
tools/throughput_ledger.sh bin/ttdd <tag> 64    # default capacity 2,880
# capacity override: TTDD_CACHE_CAPACITY=2240 tools/throughput_ledger.sh ...
```

A/B discipline: same binary, interleaved A,B,A,B; adopt only if **both**
slowest-rank tok/s and `experts.load` improve in **every** pair, with exact
64-token output, zero swap, complete windows and ≤5,120 MiB/node. The 5-token
gate alone is not enough for a kernel change.

## 8. Open work / next steps

1. **Remaining parity-neutral code levers not yet implemented at scale:**
   indirect/pre-encoded command buffers (ICB) or broader kernel fusion for the
   67 ms host term; removal/sharding of replicated HC/router/PLE work. These
   are large Metal/runtime redesigns; validate each with the ledger.
2. **Structural limits:** expert I/O (74 ms serial, 72.9% hits) and the two
   per-layer rings (~80 ms in situ) dominate. Reaching 10+ tok/s needs one of:
   a lower-byte expert model (Q2/Q3 or smaller working set — owner quality
   decision), nodes with ≥24 GB RAM (experts resident), or a new
   partitioning/collective architecture.
3. **M6-3 vision input** for Qwen 3.8 Flash Next is recorded as a requirement
   (`docs/redesign/2026-12-04-vision-input-requirement.md`): images required;
   video only if the checkpoint supports temporal input.
4. Keep the wiki tracker/News in sync after every push. The status page dated
   2026-12-02 lags; prefer the hunt doc and tracker.

## 9. Environment quirks

- Nodes: `node1`–`node4`, key auth; the sudo password is recorded only in the local, gitignored operator runbooks (`boot_nodes.txt` / `gui_less_nodes_prompt.txt`) and must never be committed. Tailscale IPs
  are in `gui_less_nodes_prompt.txt` (gitignored). mDNS `.local` names normally
  resolve; if not, use the Tailscale IPs with `StrictHostKeyChecking=accept-new`.
- Node timezone is UTC+7; the Mac is not.
- `scp -R` fails on directories; use `tar cf - dir | ssh node 'tar xf -'`.
- `swift build --build-tests` currently fails with a module-resolution error on
  this Mac; prior test bundles were built/copied separately. Do not run tests
  locally; use node bundles per policy.
- The MacBook holds the model sources/packages under `models/` (owner-managed
  cleanup after the speed result). Do not delete them.
