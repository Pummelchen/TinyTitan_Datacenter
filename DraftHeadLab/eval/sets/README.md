# eval/sets/ — held-out eval sets (DHT-14)

Tracked here: `manifest.md` (what each set contains, frozen date, domain),
`exclusion-list.sha256` (persistent hash-exclusion list applied to all future
corpora). Large capture files (traces/argmax) are gitignored and backed up
weekly per wiki §10/§22-D.

Rules: real prompts only, never synthetic; never trained on; canary-test the
exclusion list by injecting a known eval string into a training shard and
proving it is filtered (wiki §19-E).
