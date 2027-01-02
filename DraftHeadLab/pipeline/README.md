# pipeline/ — executable pipeline stages

One subfolder per stage, mapped to wiki tasks. Stages checkpoint every 10–15 min
(wiki §8); kill anytime, resume from last checkpoint.

- `harvest/` — **DHT-05/06** trace capture + checkpointed shard writer.
  **Scope corrected by the DHT-23 design note (2027-01-02):** the production head is
  EAGLE-hybrid, so a LIGHT single-point capture of `(tokenID, finalHidden[3072],
  argmax)` from `state.finalHiddenBuf` is required even for fine-tuning the existing
  head (interface (a)); multi-tap capture only under interface (b). Instrument the
  production path, never reimplement; bit-match gate vs production decode features
  required. Also contains `extract_corpus.py` (**DHT-10 DONE skeleton**: raw text →
  dedup → JSONL shards; tested — drops duplicates, emits hashable records; Tekken
  tokenization pending, tokenizer files on nodes).
- `train/` — **DHT-02/07 DONE (smoke-validated)** — `train_head.py` MLX training
  loop mirroring the production EAGLE-hybrid interface (DHT-23 design note §1):
  embedding + Dual-RMSNorm concat → mtp_linear → residual expert block → shortlist
  lm_head; loss = argmax CE + λ·hidden-MSE. Checkpoint/resume every N minutes
  (weights + optimizer + step), train tok/s + GPU memory measurement, bf16/grad-accum
  options. Smoke test PASS: loss 9.1 → 0.17 across a resume boundary; 4 bugs found
  and fixed (see docs/dht07-smoke-results.md). `smoke_mlx.py` = DHT-02 memory probe.
- `repack/` — **DHT-08** re-pack tool (extend `tools/convert_mistral5nano.py`).
  WRITES TO A STAGING DIRECTORY ONLY — never into live model dirs on the nodes
  (wiki §19-D). Promotion is a separate explicit copy (DHT-18) with SHA-256 + backup.
- `orchestrate/` — **DHT-09 DONE (skeleton, dry-run only)** — `orchestrator.py`:
  idle window (01:00–07:00), sentinel stop file, disk pre-flight, 8-step plan
  mapping to DHT tasks, morning-report generator, dead-man's-switch note.
  Safety interlock verified: real (non-dry-run) execution HARD ABORTS while the
  TODO-NODES probes (production activity, node reachability) are unimplemented.
  Do not implement node touchpoints until the owner frees the nodes.
