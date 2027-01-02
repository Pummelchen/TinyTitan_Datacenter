# tools/ — support tooling

Implemented (2027-01-02, MacBook session 2, all tested):

- **DHT-25 DONE** — `scan_secrets.py` secrets/PII scanner + `test_scan_secrets.py`
  (11/11 PASS). Pattern classes: GitHub PATs, API keys, high-entropy assignments,
  private-key blocks, creds-in-URL, Tailscale/private IPs, internal ssh URLs, emails.
  Line-level suppression via `dht25-allow:<class>` marker. Positive control verified:
  flags the real Tailscale IP in repo AGENTS.md. Per-night budget enforcement and the
  acceptance-rate circuit-breaker spec remain open (need DHT-04 baseline).
- **DHT-26 DONE** — `validate_artifact.py` safetensors validator +
  `test_validate_artifact.py` (10/10 PASS): schema shape/dtype check, all-finite
  check (incl. bf16 exponent-bit NaN detection), SHA-256 record. Catches the DHT-07
  NaN-gradient bug class at the artifact level.
- **Backup DONE (skeleton)** — `backup.sh` weekly rsync (RPO ≤ 1 week, wiki §22-D);
  dry-run + real run tested to a local second location. Restore test before Phase 3
  remains open. Set `DHT_BACKUP_DEST` to the real destination.
