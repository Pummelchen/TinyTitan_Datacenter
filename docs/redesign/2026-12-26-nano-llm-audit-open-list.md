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

### Deferred (documented open work)

- [ ] **B12** multi-lane DCP sparse cold-row overlap (batched hot gather + overlapped lane preads,
      remove per-lane blocking `commitAndWait` and heap copies).
- [ ] **C2 residual** chain-hashed immutable SSD KV segments / delta checkpoints beyond the
      self-contained cap (RAM metadata edge states are implemented).
- [ ] **C3** DSA cold-KV row working-set cache (per-slot cross-token RAM cache of selected cold
      rows, epoch-invalidated on rewind/reset).
- [ ] **C4** MTP active-vocabulary candidate cache (prompt bitmap + recent target top-k rows via
      lm_head row-gather) to cover out-of-shortlist tokens.
- [ ] **C6 residual** separate metric namespaces for tokenization sub-kinds/toolrender; remove
      remaining per-lookup cache_stats writes on the hot path.
- [ ] **O7 residual** replace 4× mask allGather with raw-L2 rank-0 broadcast when a tested
      broadcast primitive is available.
- [ ] **B5 residual** `prompt_cache_retention: in_memory` storage-policy semantics.
- [ ] **B6 residual** enforce a minimum separation between extra breakpoint stops and coalesce
      tiny 1-token tails; current fix removes the off-by-one boundary, filters >cap stops and
      restores block-grid alignment.
- [x] **Monitor v80** cache footer layout — `CACHE DISK` and `CACHE ENTRIES` rows now align
      values directly under node1–node4 columns (no inline `n1 … n2 …` string).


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
