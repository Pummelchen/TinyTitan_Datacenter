# Handover prompt — Mistral 5 Nano zero-swap / Qwen residency path

You are continuing TTDD work in `/Users/andreborchert/Downloads/TinyTitan_Datacenter`
on branch `audit/2026-12-14`. The source HEAD at handover is `98d9de1d`.
The zero-swap goal is `goal-38d6b4fd-05a7-443b-8b2f-baf82e0e57d0`. If the
goal is not active in your session, resume it first: eliminate Mistral memory
pressure so the real serving load runs with **0 MB swap on all four 8 GB
nodes**, by reusing Qwen's residency path. Keep Mistral's GDP/sparse-MQA/MoE
compute kernels.

## Current owner fixture

- `/Users/node1/Downloads/TTDD/run/mistral-owner-prompt-11497.json`
- **11,497 tokens** (not the earlier 11,191 count)
- SHA-256 `5c362c4f61b4960fbbd7080e4aafae926589baf5c3af912d0ff38d1b3631f7b3`
- Server replay env:
  `MISTRAL_SERVE_REPLAY_PROMPT_IDS_FILE=/Users/node1/Downloads/TTDD/run/mistral-owner-prompt-11497.json`

## What is actually wrong

Mistral is already correctly four-way split (all 512 experts per node, but
only 1/4 of each expert's channels; record = 816 KiB). The problem is the
runtime residency path, not sharding.

The decisive memory map (`vmmap`/`footprint` on rank 0 during the exact
fixture at 1,536 tokens) showed:

- **5.7 GB `IOAccelerator (graphics)` in 255,675 Metal regions**
- ~1.5 GB malloc
- only ~0.9 GB file-backed
- swap reached ~2.7 GB at 1,536 tokens and ~8.7 GB at 4,608 tokens

That is per-call MTLBuffer churn. Qwen's slab/L1-L2, persistent model and
F_NOCACHE/MTLBuffer reuse path avoids it.

After adding persistent expert-record slots and batch-8 MoE/FFN scratch
buffers (commit `81476f20`), the same run measured:

- IOAccelerator graphics **2.035 GB / 1,947 regions**
- swap **~689 MB at 1,536 tokens**
- prefill ~12.2 tok/s
- at 3,328 tokens (DCP fallback) it grew again to ~2.85 GB / 51,616 regions,
  swap ~1.096 GB

That second growth was the per-token DCP path. Sparse/GDP batch-8 reuse
(`66af14b8`), single-token sparse/indexer/LayerNorm reuse (`0f88a16a`,
fixed by `98d9de1d`) were committed and built into the deployed binary
(`mistral-run/ttdd` SHA-256
`28f06e269623e63b0bc78e644d9688e6ae624eccea1ab66f03482cde6b52fe63`), but the
last run was stopped before its memory map/result was captured. **The latest
scratch build is not yet physically validated.**

Other current state:

- Exact clean boot showed swap 0; F_NOCACHE + mmap weights alone still swapped.
- Current nodes have ~300 MB residual OS swap after stopping the server.
- Mistral server is stopped; cluster watchdog was booted out.
- Qwen's node1 payload is 42 GB (dense 1.8 GB, embed 182 MB, PLE 24 GB,
  routed experts 16 GB) yet runs at zero swap. Mistral node1 is 15 GB
  (trunk 3.5 GB, routed experts 11 GB, MTP 0.4 GB). Total package size is
  not the explanation.
- Mistral per-request batch model lifecycle and heap `Data` expert cache
  are still far from Qwen's persistent model + slab/L1-L2 + file-backed KV.

## Immediate next steps

1. Reboot nodes if needed for a clean swap baseline. **After reboot the
   LaunchDaemon watchdog may auto-start a server without test env**; boot it
   out before starting a test server:
   `launchctl bootout system/com.pummelchen.tinytitan-watchdog`.
2. Deploy/start the latest binary with the exact replay environment and:
   - `MISTRAL5NANO_F_NOCACHE=1`
   - `MISTRAL5NANO_MMAP_WEIGHTS=1`
   - `MISTRAL_SERVE_BATCH_PREFILL=1`
   - `MISTRAL5NANO_SERVE_CACHE_SLOTS=512`
   - `MISTRAL5NANO_EXPERT_UNION=1`
   - `MISTRAL5NANO_PREFILL_POSITIONS=256`
   - capture/replay env above
3. Send the replay request and capture `footprint -p <rank0pid>` at ~1,536 and
   ~3,300 tokens. Verify the latest single-token sparse/indexer/LN caches
   removed the DCP region growth.
4. Audit correctness/thread-safety of the new persistent scratch caches
   (`Mistral5NanoLayerNorm` output cache by dimension, partial-attention
   scratch shared between local/all-visible paths, indexer scratch, single
   sparse projection). Current serving is serial, but batch/parallel paths
   must be checked.
5. Continue toward Qwen's residency path:
   - Qwen `SynchronizedGlobalExpertCache` + `POSIXExpertVictimCache`
   - MTLBuffer `expertSlab` and direct `NVMeSliceReader` loads
   - persistent model lifecycle per rank (remove per-request model creation)
   - file-backed sparse KV / indexer-in-RAM policy
   - paged trunk/shared weights
   - do not reintroduce swap.
6. Only after 0 MB swap on all four ranks with the exact fixture, validate
   token/logit exactness and resume prefill/decode performance work
   (targets ~15–17 / 9–11 tok/s are still unmet; best measured prefill
   ~11.9–13.4 tok/s, short decode ~7–7.9, long decode ~6.5).

## Useful references

- `docs/redesign/2026-12-20-mistral-qwen-residency-migration.md`
- `docs/redesign/2026-12-20-mistral5nano-performance-plan.md`
- Qwen: `Sources/Runtime/GlobalExpertCache.swift`, `Sources/Runtime/NVMeSliceReader.swift`,
  `Sources/Runtime/DistributedBackend.swift`, `Sources/CLI/ProductionRuntime.swift`.
- Build on node1:
  `cd ~/Downloads/TTDD/release-token-usage-d74a6609 && swift build --configuration release --product ttdd --scratch-path .build/m2-release --disable-automatic-resolution`
- Deployed binary: `/Users/node1/Downloads/TTDD/mistral-run/ttdd` (same on nodes 2–4 under each user).
- Server flags: `serve --engine mistral --rank <N> --packages ... --port 8089 --timeout 300`.
- Watchdog LaunchDaemon: `com.pummelchen.tinytitan-watchdog`; it launches without
  capture/replay/nocache env, so do not leave it running during controlled tests.

No zero-swap gate has been passed yet; do not report it as complete.
