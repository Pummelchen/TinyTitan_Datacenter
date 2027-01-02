# tools/ — support tooling

- **DHT-25** secrets/PII scanner (runs on every corpus shard before tokenization),
  API-key handling checks, per-night budget enforcement, acceptance-rate
  circuit-breaker spec (auto-disable via `TTDD_NANO_MTP=0` below the DHT-04 baseline).
- **DHT-26** candidate artifact validator: tensor shapes/dtypes vs engine
  expectation, all-finite check, SHA-256 record; single-rank smoke load behind env
  gate before any 4-rank rollout. NO cluster load before this passes (wiki §19-G).
- Backup scripts: weekly rsync of checkpoints + corpora + eval sets to the second
  location (wiki §22-D, RPO ≤ 1 week); restore test before Phase 3.
