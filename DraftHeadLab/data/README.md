# data/ — corpora and data governance (DHT-10..13, DHT-21)

Large corpus files are gitignored (regenerable from source; backed up weekly per
wiki §10/§22-D). Tracked here: per-source provenance notes and shard manifests.

Governance summary (wiki §7 wins on conflict):
- Sources: D1 TTDD repo, D2 FXAI repo/wiki (FXAI governance applies), D3/D4 domain
  material, D5 Yahoo Finance (no future data, FXAI rule D-51), D6 DeepSeek API
  (synthetic, labeled, never in eval sets), D7 production prompt distribution
  (owner privacy review; 30-day retention cap, encrypted, verified deletion).
- Every shard: dedup → DHT-14 hash-exclusion list → DHT-25 secrets/PII scanner →
  tokenize with the EXACT production chat template incl. the 2,048-token system
  prompt (not raw text) → provenance recorded per shard.
- DeepSeek egress (§22-B): only public/synthetic content sent as prompts — never
  FXAI proprietary code, production logs, credentials, or unpublished work.
- Supervision targets are the TARGET MODEL's own predictions, never text-author
  tokens (wiki §16-B).
