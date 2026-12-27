# Prompt/Template Cache Gap Closure (Four Prompt Layers)

**Date:** 2026-12-26
**Scope:** Follow-up to `2026-12-26-nine-sqlite-caches-and-monitor-cache-page.md`

This change closes the gaps identified for the four prompt layers:

1. chat template frame/rendering
2. TTDD system template (`TTDDSystemPrompt`)
3. invisible OpenCode CLI system + tooling preamble
4. large first user-prompt templates

## Implemented gaps

| Gap | Implementation |
|---|---|
| Whole-prompt-only tokenization cache re-tokenized everything on every user change | **Piecewise tokenization cache** (`tokseg-v1|fingerprint|sha256(text)`) in `tokenizePromptDetailed`; chat messages, tool/system content blocks, and user-template segments are assembled from cached token segments. Full prompt tokens + milestone positions are cached under `tok-v2`. |
| Template frame/settings token lookup rebuilt each request | `Mistral5NanoTokenizer` caches special template token IDs and per-effort `[MODEL_SETTINGS]` token arrays (`encodeChatWithBoundaries`, `cachedSettingsTokens`). |
| Wire JSON/base64 rendering rebuilt every request | `encodeChatPrompt` caches the rendered chat wire string in SQLite (`chatwire-v1|fingerprint|hash(messages+options+tools)`) when there are no media attachments. |
| Rendered tool instruction string rebuilt every request | `renderToolInstructions` caches the rendered `<tools>…</tools>` system block in the SQLite `tool_catalog` cache (`toolrender-v1|fingerprint|canonical tools`). |
| TTDD system milestone hardcoded at 2,048 (slightly inside ~2,087-token prompt) | All ranks load the compact tokenizer at serve startup and register the runtime-measured **exact TTDD system-prompt token boundary** via `NanoDistributedBackend.registerDynamicPinnedMilestones`. `TTDD_NANO_PREFIX_MILESTONES` can override the base list. |
| Invisible system+tools boundary not aligned to exact token end | `tokenizePromptDetailed` returns the exact `leadingSystemEnd` boundary from `encodeChatWithBoundaries`; it is captured as a per-request pinned snapshot (safe across slots/restarts) even when the client prompt length differs from 8,576. |
| Client prompt-cache breakpoints/TTLs parsed but ignored by Mistral serve | Mistral serve adapter now wires `applyPromptCacheTTL`, `applyPromptCacheBreakpoints`, and `applyPromptCacheBreakpointTTLs`; positions are captured as pinned snapshots (continuous-four via new `.capturePinnedSnapshot` control action across ranks; single-stream via `Mistral5NanoServeRequest.prefixMilestones` header fields). Custom TTLs are honored by `NanoPrefixCachePersistence.store`. |
| Block checkpoints capped at 8,576 tokens, limiting large user templates | Self-contained snapshot limit raised to **16,384 tokens** default (`TTDD_NANO_MAX_SELF_CONTAINED_TOKENS` opt-in override, clamped `64...131,072`). |
| Coarse 2,048-token checkpoint stride | Optional **dense checkpoint stride** (`TTDD_CACHE_DENSE_BLOCK_TOKENS`, e.g. 512/1024, limited by `TTDD_CACHE_DENSE_LIMIT_TOKENS` default 32,768). Default 2,048 remains because each checkpoint carries ~19 MiB fixed GDP state. |
| Prompt layout guidance missing | Guidance below. |

## Prompt layout guidance

Prefix attention reuse is strictly causal: reuse stops at the first differing token.
For large initialization/user templates:

1. Place **static instructions/templates first**, project-specific variables (names, paths,
   repository URL, timestamps) last.
2. Put the invisible tool/system preamble before all user text (already done by
   `TTDDSystemPrompt.inject` and `encodeChatPrompt`).
3. If the client supports it, send an explicit `prompt_cache_breakpoint` / `cache_control`
   at the end of a stable template block; Mistral serve now captures a pinned snapshot there
   and honors the requested TTL.
4. Avoid putting volatile values (timestamps, session IDs, random nonce) early in the first
   user prompt or tool schema; they collapse the shared prefix to a short distance.
5. Keep tool schemas canonically serialized (stable ordering); `toolrender-v1` and the
   tool-catalog cache then stay warm.

## New/updated environment controls

- `TTDD_NANO_PREFIX_MILESTONES` — comma-separated pinned milestone token counts (parsed values
  filtered to `64...32768`; default `2048` plus the extended `8576` milestone and the dynamic
  TTDD boundary, also filtered to `64...32768` at registration).
- `TTDD_NANO_MAX_SELF_CONTAINED_TOKENS` — max tokens for self-contained snapshots and block
  checkpoints (default `16384`, clamp `64...131072`, resolved once at backend init by
  `PrefixEnvironmentConfig.resolve`). Static pinned milestones, client breakpoint milestones, and
  block-checkpoint boundaries are all filtered to `<= maxSelfContainedSnapshotTokens`
  (`NanoDistributedBackend`, `Mistral5NanoServeCommand`, and
  `NanoPrefixCachePersistence.nextBlockCheckpointBoundary`), so raising the cap never splits
  prefill at uncapturable positions.
  Note: raising the cap does **not** enlarge the `TTDD_NANO_PREFIX_MILESTONES` parse range, which
  stays `64...32768`.
- `TTDD_CACHE_DENSE_BLOCK_TOKENS` — optional dense checkpoint stride below 2048 (off by default).
- `TTDD_CACHE_DENSE_LIMIT_TOKENS` — max token position for dense checkpoints (default `32768`).

## Tests / verification

- `TTDDCacheStoreTests` includes `testPrefixHashBindsEngineFingerprint`.
- `NanoPrefixCachePersistenceTests` continues to cover streaming codec + SQLite/mapped load/store.
- Node1 release build/test verification follows the standard build gate.
