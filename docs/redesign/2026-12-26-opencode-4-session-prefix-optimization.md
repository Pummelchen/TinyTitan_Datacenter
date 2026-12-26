# OpenCode CLI 4-Session Prefix-Snapshot Optimization (Mistral 5 Nano, 0–5% Ladder)

**Date:** 2026-12-26
**Commits:** `2a45b8f2` (extended prefix snapshot), `aa2822da` (test runner `--test-binary` / stop-pattern fix), `295111b8` (q8 slot hot rings 4,096)
**Candidate binary:** `mistral-run/ttdd-opt` on `node1`–`node4`, SHA-256 `e6e5b1b2f226b7948491899aa73942d0799dd9a4e5f94ef3fdf9f1e2b67acd31` (earlier snapshot-only candidate was `5ee62787…`)

> **Measurement golden baseline (owner designation 2026-12-26):** the 24-cell OpenCode CLI
> multi-stream reality matrix (`0%..5%` × `1..4` staggered real sessions, 8-bit KV,
> continuous-four, unlimited 10-chapter replies) is TTDD's canonical real-session measurement
> baseline. Preserve its outputs and compare future engine optimizations against the same
> matrix and protocol.

## 1. Problem observed in the live OpenCode CLI matrix

Real OpenCode CLI sessions share an ~8,668-token system+tools prompt prefix (only the final
user message differs), but the continuous-four server only had a self-contained
**2,048-token** pinned snapshot (`NanoDistributedBackend.pinnedSystemPrefixMilestone = 2_048`,
`NanoSparseKVStore.allVisibleLimit = 2_048`). All snapshots larger than 2,048 tokens were
in-place rewind only on the same slot.

Baseline 0% results (`logs/opencode-reality-check-baseline-0pct`, `ttdd-test` from `ead4eda7`):

| Cell | Stream | Prompt cache read | Prefill | Decode | Output | Wall |
|---|---|---:|---:|---:|---:|---:|
| `0%` ×1 | S1 | 2,048 | 183.6 s | 11.07 tok/s | 3,784 | 525.5 s |
| `0%` ×2 | S1 | 8,671 (in-place repeat) | 3.3 s | 2.88 tok/s | 3,253 | 1,132.7 s |
| `0%` ×2 | S2 | 2,048 | **566.3 s** | 5.58 tok/s | 4,138 | 1,308.2 s |

S2's 6,620 new system-prompt tokens took 566 s because the continuous-four scheduler
interleaves a `B = 64` prefill chunk after every 4 decode steps (3× slower than the 183.6 s
solo cold prefill), starving S1's decode.

## 2. Implemented optimization

### 2.1 Extended self-contained pinned prefix snapshot (`8,576` tokens)

- `NanoDistributedBackend` now exposes `extendedPinnedPrefixMilestone` (default **8,576** tokens
  = `134 × 64`; override with `TTDD_NANO_EXTENDED_PREFIX_MILESTONE`, `0` disables) and
  `pinnedPrefixMilestones = [2_048, 8_576]`.
- Both single-stream `prefill()` and the continuous-four `MistralContinuousFourScheduler` stop
  their prefill chunks exactly on every uncaptured pinned milestone
  (`nextUncapturedPinnedPrefixMilestone(cursor:promptTokens:)`).
- `captureSlotPrefixSnapshot` / `capturePrefixSnapshot` capture immortal self-contained
  snapshots for pinned milestones up to `maxSelfContainedPinnedTokens` (8,576).
- `NanoSparseKVStore.captureShortContextSnapshot` and `restoreShortContextSnapshot` now support
  owned-row counts larger than the hot ring (`hotCapacity = 1,024` per slot): cold rows are read
  from the `F_NOCACHE` per-block SSD files during capture and written back during restore
  (64-row chunks), while hot rows copy in RAM. All K/V data stays in native compressed encoding
  (8-bit `q8Group64` default), so restore has zero re-quantization drift.
- `NanoMTPDraftEngine.captureShortContextSnapshot` no longer limits snapshots to `<= 2,048`
  tokens, so 1%–5% MTP-enabled tiers capture/restore the extended pinned snapshot too.
- `selectBestFreeSlot` uses a 256-token affinity margin past the longest pinned snapshot so
  distinct new OpenCode sessions pick empty slots `1..3` and restore the extended snapshot
  instead of treating the shared system prompt as a warm multi-turn continuation.
- Snapshot memory for 8 sparse blocks at 8,576 tokens is ~22 MiB/node of host arrays; no new
  `MTLBuffer`/`IOGPU` allocations.

### 2.2 Slot affinity and q8 slot hot rings (`295111b8`)

The first optimized `0%` ×1 OpenCode cell restored the snapshot and prefilled only `7.5 s`
(vs `183.6 s`), but it was routed to slot1 whose host KV hot ring is only `1,024` owned
rows/rank (`4,096` global tokens), leaving most of the 8,672-token prompt KV on SSD and
slowing decode to `8.51 tok/s` versus slot0's `4,096`-row hot ring (`16,384` global tokens,
baseline `11.07 tok/s`). It would also bypass the solo-MTP fast path (`activeSlots.count == 1
&& activeSlots[0] == 0`).

Fixes:
- Reverted `selectBestFreeSlot` to the `+44`-token affinity margin so solo/new sessions sharing
  the pinned system prefix reuse slot0 (4,096-row hot ring + solo MTP); distinct conversations
  still use slots `1..3`.
- Made `q8Group64` continuous-four slots `1..3` default to **4,096-row hot rings** as well
  (`TTDD_NANO_KV_EXPAND_HOT=1` raises to 8,192). Measured effect: `kv=8bit(106.2 MiB,
  saved=21.8 MiB, hot=16K)` vs `68.0 MiB / saved=60.0 MiB`, **0 new swapouts** during warm
  restore/prefill/decode, and a warm slot1 request restored 8,576 cached tokens + 92 prefill
  + 39 decode in `7.72 s`.

### 2.3 Runner fixes

- `tools/run_opencode_reality_detached.py`: `--test-binary` option (default
  `./mistral-run/ttdd-test`) so the candidate binary can run as `mistral-run/ttdd-opt` without
  touching `ttdd` or the emergency fallback `ttdd-test`; `stop_cluster_ranks()` now matches all
  `mistral-run/ttdd* serve` / `bin/ttdd* serve` variants.

## 3. Verification

### Unit tests (node1, Swift 6.4.4, Metal)

- `NanoDistributedBackendTests.testExtendedPinnedSnapshotRoundTripsColdOwnedRows`: passed
  (`0.259 s`) — 800 owned rows with 512-row hot ring (288 cold rows) round-trip bit-for-bit.
- `NanoDistributedBackendTests.testSelfContainedShortContextSparseAndIndexerSnapshotRoundTrip`:
  passed (`0.042 s`).
- SwiftLint: 0 violations in all 6 changed Swift files.
- Runner unit tests: `tools/tests/test_run_opencode_reality_detached.py` 3/3 passed.

### Direct API qualification (4-node `ttdd-opt`)

0% tier (`TTDD_NANO_QUALITY_LOSS_PCT=0`, 8-bit KV, continuous-four):

| Test | Prompt | Cached | New prefill | Wall | Swapouts |
|---|---:|---:|---:|---:|---:|
| Cold | 10,100 | 0 | 10,099 | 246.94 s | +0 |
| Warm | 10,100 | **8,576** | 1,523 | 42.23 s | +0 |
| Warm repeat | 10,100 | **8,576** | 1,523 | 42.19 s | +0 |
| 4 parallel (all slots) | 10,102 each | **8,576** each | 1,525 each | 277.0 s total | +0 |

1% tier (`TTDD_NANO_QUALITY_LOSS_PCT=1`, MTP enabled, `L1=2,472+160`, `qLoss=1%`):

| Test | Prompt | Cached | New prefill | Wall | Swapouts |
|---|---:|---:|---:|---:|---:|
| Cold | 9,247 | 0 | 9,246 | 205.41 s | +0 |
| Warm | 9,247 | **8,576** | 670 | 18.11 s | +0 |

### Real OpenCode CLI matrix (optimized, `ttdd-opt`)

Run in progress in `logs/opencode-reality-check` (`out-opt2`, launchd PID `93278`; baseline
preserved in `logs/opencode-reality-check-baseline-0pct`, first pre-fix optimization attempt
preserved in `logs/opencode-reality-check-v1-partial`). The first `0%` cell with the earlier
binary confirmed the real OpenCode system prompt restores the 8,576-token extended snapshot and
prefills only ~96 tokens (`prefill` `4.76–7.54 s` vs `183.6 s` baseline).
