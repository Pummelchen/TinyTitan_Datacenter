# Coding-session feature implementation progress (2026-12-17)

This is the provider/API expansion requested after the Batch A work. The running
`ttdd` is still the `81cb7dd0` build; these changes are source-only.

## Implemented in this phase

### Qwen Cloud image generation inside TTDD
`POST /v1/images/generations` now forwards the OpenAI-compatible image request
directly through TTDD's Qwen Cloud client:

- `TTDD_QWENCLOUD_IMAGE_MODEL` selects the image model (default
  `qwen-image-3.0-pro`);
- the client's model name is replaced with the configured image model;
- `image` is passed through for Qwen's text-to-image / image-to-image editing
  extension field;
- requests fail closed with 503 when no Qwen Cloud key is configured;
- `POST /v1/images/edits` currently returns 501 because Qwen Cloud's
  OpenAI-compatible image protocol uses `/images/generations` with the `image`
  field rather than OpenAI's multipart `/images/edits`.

### Qwen Cloud embeddings inside TTDD
`POST /v1/embeddings` forwards the OpenAI-compatible embedding request to Qwen
Cloud:

- `TTDD_QWENCLOUD_EMBEDDING_MODEL` selects the embedding model (default
  `text-embedding-v4`);
- the client's model name is replaced with the configured embedding model;
- it fails closed with 503 when no Qwen Cloud key is configured.

Both routes use the same Qwen Cloud bearer key and OpenAI-compatible base URL as
the existing gateway. Mocked `Send` transport tests verify URL, auth header,
rewritten model, and fail-closed behavior.

### Background Responses and cancel
`POST /v1/responses` accepts `background: true` and returns a queued response id;
generation runs on a background thread and writes the completed response under
that same id once it finishes. `GET /v1/responses/{id}` polls queued,
in-progress, cancelled or failed state, and
`POST /v1/responses/{id}/cancel` cancels the in-flight generation. A background
task that observes cancellation removes any late stored copy. `DELETE` of an
active background response cancels/removes the job.

### Prompt-cache TTL
OpenAI `prompt_cache_options.ttl`, `prompt_cache_retention`, and per-breakpoint
`ttl`, plus Anthropic `cache_control.ttl`, are now parsed into a per-request TTL.
The TTL is propagated to every worker rank and stored with the local prefix
snapshot; expired snapshots are discarded before restore. Defaults follow the
provider contracts (OpenAI 30 minutes; Anthropic 5 minutes). The existing
enable/disable policy is unchanged.

### Already provided by the opt-in gateway
Qwen Cloud's hosted web-search/extraction and cloud-model requests are already
forwarded by the existing gateway. Image generation and embeddings now have
native TTDD endpoints rather than requiring the caller to talk to Qwen Cloud
directly.

## Still open from the coding-session list

- OpenAI Responses compaction/context management and standalone
  `/v1/responses/compact`.
- Anthropic compaction and context editing.
- Exact prompt-cache breakpoint positions (TTL is now enforced, but the local
  snapshot still caches the whole prompt minus the final token rather than
  multiple breakpoint-bounded prefixes).
- Local or provider-backed vector stores and file search.
- Vector-store/file-search API and tool-loop integration.

These are not claimed complete. The provider image/embedding routes avoid adding
local image or embedding models, which the current 8 GiB nodes do not have.

## Verification

- `APIFeaturesTests` now has 20 tests (two background/cancel tests added).
- Focused regression suite on node1: 229 tests passed, 0 failures.
- SwiftLint clean.
