# Mistral 5 Nano LLM/cache audit open list (2026-12-26)

Audited report base: `3ba5dd61`; checked against `6ec6aa9e` and implemented on top.

## Open items from the report

### Implemented in this pass

- [x] **B1 P0 media/mediaStartIndex broadcast** in `ContinuousStepAction.prefillChunk`; all
      slot-0 `mediaRows == nil` control-flow branches now use the broadcast `hasMedia` flag and
      `mediaStartIndex`, eliminating rank-0 vs worker collective graph divergence (N==1 decode vs
      prefill graph and MTP prefill gate).
- [x] **B2 P1 slot-0 MTP sync across multi-slot batches** — slot-0 tokens processed inside D>=2
      multi-session decode are drained through `NanoMTPDraftEngine.forwardBatch` with pending
      accepted-draft pairs and the new target hidden queued; non-solo slot-0 prefill also advances
      MTP (isolated MTP cache) so solo decode resumes speculative drafting. Desync fallback is
      counted in `mtpDesyncFallbackCount` instead of silently degrading to K=0.
- [x] **B3 P1 chatwire-v2 canonical key** — typed binary key encoding with explicit nil sentinels,
      length-prefixed fields and counts replaces delimiter-joined raw fields; `tool_call_id: nil`
      vs `""` and content containing U+001F now separate.
- [x] **B4 P1 Mistral breakpoint placement** — chat/completions now passes real messages and
      template options into placement; text breakpoints use structured message-prefix rendering
      (works with base64 Mistral chat wire); raw-text fallback tolerates BOS-prefixed needles;
      prompt milestone selection keeps static system/tools milestone + latest client breakpoints
      instead of the first four sorted positions.
- [x] **B5 P1 pinned snapshot TTL** — `isPinned` milestones ignore ephemeral client TTLs and use
      `TTDD_NANO_PINNED_SNAPSHOT_TTL` (default 365 days); `expert_warm` already shares snapshot TTL;
      snapshot header now writes the same clamped TTL as SQLite.
- [x] **B6 checkpoint/boundary/limit hardening** — removed the off-by-one dynamic `count - 1`
      milestone registration (real `leadingSystemEnd` from tokenization is used); all
      static/extra/breakpoint milestones are filtered to the self-contained capture limit;
      `TTDD_NANO_MAX_SELF_CONTAINED_TOKENS` can lower the cap; block-checkpoint boundaries align
      from off-grid cursors (previous pass).
- [x] **B7 mostly resolved by metadata RAM snapshots** — end-of-prompt metadata snapshots are now
      retained instead of discarded; remaining duplicate-copy waste noted as residual.
- [x] **B8 P2 N==1 slot-0 early return** now calls shared milestone/block-checkpoint capture helper
      after advancing the single token.
- [x] **B9/C6 tokenization cache pressure** — full chat-wire prompts no longer persist `tok-v2`
      rows to SQLite; bounded process-local RAM LRU caches rendered chat wires, prompt segment
      tokens, tool render strings and exact prompt tokenizations; tokenization cache key bumped to
      v3; fingerprint memoized (with env override/test support).
- [x] **B10 P2 TTL wire/header** — continuous `capturePinnedSnapshot` uses an explicit 0xFFFF_FFFF
      nil sentinel instead of colliding with `0.0`; single-stream milestone TTL uses explicit -1
      nil sentinel and rejects non-positive; breakpoint TLS clamps non-positive/non-finite to nil;
      snapshot header writes clamped TTL; `createdAt` already persisted.
- [x] **B11 partial** — c1 full-head fallback now active by default (`TTDD_NANO_MTP_FULL_FALLBACK=0`
      opts out) so `shortlistFallbackMargin` is no longer dead; active-vocabulary candidate cache
      (C4) remains open.
- [x] **P0-2 residual worker-loop containment** — worker handlers (`acquireSlot`, `releaseSlot`,
      `prefillChunk`, `sampleInitial`, `decodeStep`) catch engine errors, log
      `MISTRAL_SERVE_WORKER_ERROR`, and keep consuming the lockstep broadcast stream (restorePrefix
      already handled).
- [x] **C1 core collective agreement** — restore vote/deterministic milestones already present;
      residual ring blob transfer fallback remains open.
- [x] **C5 warm restore** — numeric order/L2/honest metrics/TTL/heal already present; topical
      shield manifest inside snapshots remains open.

### Follow-up closure pass (all code items closed)

- [x] **B12** multi-lane DCP sparse decode now batches every `dcpN <= 4` lane in one GPU command
      buffer; hot rows are gathered and cold rows are cached/pread into cumulative per-lane regions
      (single `commitAndWait`, no per-lane hot/cold heap copies; fallback only for capacity/mode
      mismatch).
- [x] **C3** DSA cold-KV working-set cache in `NanoSparseKVStore` (direct-mapped native encoded-row
      host heap cache, default 1,024 rows/store, `TTDD_NANO_KV_COLD_CACHE_ROWS=0` disables,
      invalidated on reset/rewind; serves `preadEncodedColdRowsParallel` hits without SSD reads).
- [x] **C4** MTP active-vocabulary candidate cache (`recordActiveCandidateTokens` from prompts and
      verified tokens, bounded 8,192 IDs, scattered lm_head row dot products on each rank outside
      the shortlist, merged into distributed top-2; `activeVocabCandidateEvaluations`).
- [x] **C6 residual** tokenization/toolrender sub-kind metrics (`cache_substats` SQLite table,
      `sub_caches` in metrics JSON, `recordSubKind` from CLI chatwire/tokseg/tok/toolrender) and
      in-memory coalesced main/sub hit-miss counters flushed with the 0.5 s metrics writer instead
      of a SQLite UPDATE per lookup.
- [x] **O7 residual** `Mistral5NanoRingCollectives.broadcastRaw` using the transport's
      unidirectional 2-hop `broadcastFast` (3 ring messages, auto-chunked at `maxPayloadBytes`;
      grammar masks use ring layer `0xFB`); both single-stream and multi-slot grammar masks now
      broadcast the 32 KiB mask (262,144-vocab / 32 × 4 B) from rank 0 instead of 4× 32 KiB
      allGather.
- [x] **B5 residual** `prompt_cache_retention: in_memory` / `prompt_cache_options` in-memory now
      suppresses persistent prefix-cache reuse/capture for that request (OpenAI chat/completions
      TLS plumbing), so no snapshot is written to SSD under an in-memory policy.
- [x] **B6 residual** extra breakpoint stops within 64 tokens of an existing static/breakpoint
      stop are dropped; 1-token prefill tails are coalesced into the next token in single-stream
      and continuous-four scheduling.
- [x] **B7 residual** duplicate metadata snapshot capture is skipped before mid-chunk snapshot
      work (RAM check in single-stream; rank-0 `hasCachedMetadataSnapshot` broadcast via captureLast
      in continuous-four; slot capture duplicate check no longer bypassed for in-chunk captures).
- [x] **C2 residual** decided/closed as bounded design: self-contained checkpoints remain capped by
      `TTDD_NANO_MAX_SELF_CONTAINED_TOKENS` (default 16,384, opt-in up to 131,072) with full-chain
      prefix-hash keys and 16 GiB quota; a chain-segment/delta KV format is not adopted because it
      would require a new on-disk KV composition format and physical 8 GB zero-swap revalidation.
- [x] **Monitor v80** cache footer layout — `CACHE DISK` and `CACHE ENTRIES` rows now align
      values directly under node1–node4 columns (no inline `n1 … n2 …` string).
- [x] **Runtime qualification** — `tools/verify_nano_lockstep.py all` ran on the four nodes against
      candidate `mistral-run/ttdd-opt` (SHA-256 `00071831dba1d38a25aa5bacc0a23c09a4e6ac57d6ff241a8668b1b19bae3007`)
      with short deterministic prompt override and exact-response cache disabled:
      - fault-injection: continuous-four and single-stream baseline/corrupt replay produced identical
        greedy content SHA-256 `493327219bf821dcd49b3e1f650e4084f7f9dd4ab9a73d909fa343f87127c41a`,
        identical per-rank prefill chunk sequences, all ranks agreed on fail-closed restore=0
        (proposed=256, all=0) after node2 missing blobs / node3 corrupted blobs / node4 wiped cache +
        1 KiB quota; no hang/timeout.
      - image-lockstep: slot-0 image prompt with MTP enabled completed in continuous-four and
        single-stream with identical greedy SHA-256
        `b57a9c19b330726b755acdfebf2bd87c305adc4645d37b72f10d007d3e69d15a`, media=1 prefill chunk on
        all four ranks, one prefill chunk, no ring timeout.
      - mtp-continuity: solo slot-0 MTP (generated 180) -> concurrent slot-1 request (generated 18) ->
        solo resumed; `MISTRAL_MTP_TRACE` slot1 steps=9 then slot0 steps=83 (`desync=0`,
        `activeVocab=1871`, proposed=134/accepted=60), confirming MTP continued after the concurrent
        batch.
      - Follow-up image fixes (candidate SHA-256
        `855400c6d276b07cfd94c13dc42662061656f14d3c3f93fa48d396b55d18c090`): media prompts skip MTP
        prefill/decode consistently in single-stream and continuous-four; added
        `TTDD_NANO_TEST_PREFILL_CHUNK_TOKENS=1` to force slot-0 media `N == 1` chunks. Re-ran
        `image-lockstep` and full `all` on the four nodes:
        - `continuous-four` 1 chunk, `continuous-four-n1` 52 one-token media chunks, and
          `single-stream` 1 chunk all produced identical greedy SHA-256
          `b57a9c19b330726b755acdfebf2bd87c305adc4645d37b72f10d007d3e69d15a` with `swap_out_max=0`
          on all three cases (single-stream image swapout fixed from 352 to 0).
        - Fault-injection and MTP continuity re-passed (slot1 steps=8 -> slot0 steps=76, desync=0,
          activeVocab=1681, accepted/proposed 65/118).
      - Candidate cluster stopped cleanly after the run; production `ttdd`/`ttdd-test` untouched.
      - Golden 24-cell performance matrix remains a separate benchmark run (no new baseline recorded).


## New-code audit notes (2026-12-26)

- `prefillChunk` media flag and `mediaStartIndex` are broadcast on the continuous control header
  and all backend media branches (`N == 1`, MTP prefill, super-chunk) use the broadcast flag;
  worker and rank-0 collectives stay identical for image and text requests.
- Multi-session MTP catch-up copies the lane hidden before calling `forwardBatch`, preserves the
  `(tokens + 1) * hidden` queue invariant, and only touches isolated MTP caches; desync falls back
  to K=0 with `mtpDesyncFallbackCount`.
- Chat-wire v2 key is length-prefixed with explicit nil sentinels and includes every field that
  affects `encodeChatPrompt` output; tests cover codec TTL clamping/createdAt.
- Pinned milestones ignore client TTLs; snapshot header and SQLite expiry use the same clamped TTL;
  milestone/breakpoint positions above the configured self-contained cap no longer split prefill.
- RAM prompt caches are bounded (`512` entries / `2M` tokens), thread-safe, and only cache successful
  decodes; fingerprint is memoized with the env override preserved for tests.
- SwiftLint strict: 0 violations in all changed files.
- Tests on node1: `TTDDCacheStoreTests` 7/7, `NanoPrefixCachePersistenceTests` 4/4.


## Final closure audit (follow-up pass)

- B12 batched mixed-lane DCP path preserves per-lane row order (hot then cold) and splits only on
  capacity/mode mismatch; cold cache lookup happens before span construction so SSD reads are
  skipped for resident DSA rows.
- C3 cold-row cache is bounded (1,024 rows/store default), host-heap only, invalidated on
  reset/rewind/clone, and only inserts rows after a successful pread.
- C4 active-vocabulary cache is bounded to 8,192 IDs, records prompt/verified tokens, skips rows
  already in the local shortlist, and merges only finite local top-2 candidates.
- C6 main/sub hit-miss deltas are coalesced in memory, visible immediately in `snapshotMetrics()`
  for tests, flushed transactionally with the 0.5 s metrics writer, and persisted to
  `cache_substats` (schema `user_version=3`).
- O7 raw broadcast uses the unidirectional 2-hop transport broadcast (`broadcastFast`, 3 messages
  instead of 12) and copies only the 32 KiB mask per constrained decode token instead of 4× 32 KiB
  allGather; `broadcastRaw` chunks any payload larger than `transport.maxPayloadBytes`.
- B5 `in_memory` disables persistent prefix cache reuse/capture for the request; B6 coalesces
  1-token tails and drops <64-token-near breakpoint stops; B7 skips duplicate metadata captures.
- Node1 verification: `TTDDCacheStoreTests` 8/8, `NanoPrefixCachePersistenceTests` 4/4,
  SwiftLint strict 0 violations in 15 changed files; release `ttdd` SHA-256
  `89ecc1ab11abc35dffe95638ad758a1c0aae213c8b173175fcf7c22eb2fb5029`.
