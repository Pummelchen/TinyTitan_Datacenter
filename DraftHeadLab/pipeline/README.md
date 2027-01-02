# pipeline/ — executable pipeline stages

One subfolder per stage, mapped to wiki tasks. Stages checkpoint every 10–15 min
(wiki §8); kill anytime, resume from last checkpoint.

- `harvest/` — **DHT-05/06** trace capture + checkpointed shard writer.
  CONDITIONAL: only if DHT-23 chooses interface (b) (hidden-state input). Under
  interface (a) this stage is descoped — do not build it. Instrument the production
  path, never reimplement; bit-match gate vs production decode features required.
- `train/` — **DHT-02/07** head training loop (MLX provisional default, PD-10).
  Measure train tok/s and peak memory (feeds DHT-22 harvest throttling).
  Phase 1 trains on the hand-built smoke corpus; full corpora arrive in Phase 2.
- `repack/` — **DHT-08** re-pack tool (extend `tools/convert_mistral5nano.py`).
  WRITES TO A STAGING DIRECTORY ONLY — never into live model dirs on the nodes
  (wiki §19-D). Promotion is a separate explicit copy (DHT-18) with SHA-256 + backup.
- `orchestrate/` — **DHT-09** nightly orchestrator: idle window, sentinel stop,
  node-local TTL watchdog coordination, production-active pre-flight abort,
  mandatory morning report + dead-man's-switch alert (wiki §22-E).
