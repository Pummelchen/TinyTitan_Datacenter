# patches/ — DHT-05 capture patch (side-project lab build)

Additive, env-gated trace capture for the draft-head training project. **Not
committed to `V3/Sources` on main** — main-line files are owned by the other
AI agent; this patch lives here and is applied only in the node1 lab build.

## Files

- `NanoDHTCapture.swift` — new file, copy into `V3/Sources/Mistral5Nano/`.
  Env-gated singleton (`TTDD_DHT_CAPTURE=<prefix>`); when unset, zero overhead.
- `dht05-hook.patch` — one-hook unified diff against
  `V3/Sources/Mistral5Nano/NanoDistributedBackend.swift` (`advanceSingleToken`).
  Generated against committed HEAD `a92b0628`; re-verify context if main moves.

## Capture semantics

Hook fires at `advanceSingleToken(token:)` entry, where `state.finalHiddenBuf`
still holds the target final-layer hidden that produced the logits `token` was
sampled from → EAGLE training pair `(hidden_t → token_{t+1})`. Binary format:
`"DHT1"` + UInt32 hiddenSize header, then per record
`UInt64 position, Int32 tokenID, Float32 hidden[3072]` (12,300 B/record).
Each rank writes `<prefix>.rank<N>.bin` — rank files also serve as a
replication check (finalHiddenBuf should be identical across ranks).

## Lab build procedure (node1)

```bash
# 1. clean clone at pinned HEAD (avoids other agent's uncommitted WIP)
git clone --depth 1 --branch main https://github.com/Pummelchen/TinyTitan_Datacenter.git \
  ~/Downloads/TTDD/dht-lab-src
cd ~/Downloads/TTDD/dht-lab-src && git checkout a92b0628

# 2. apply patch
cp ~/Downloads/TTDD/DraftHeadLab/patches/NanoDHTCapture.swift V3/Sources/Mistral5Nano/
cd V3 && git apply ../../DraftHeadLab/patches/dht05-hook.patch  # or patch -p1

# 3. build (TB4NetC stays -O2 per Package.swift; warnings-as-errors)
swift build -c release --product ttdd

# 4. run cluster with capture (MTP off, greedy) — see eval/run_mtp_baseline.sh
#    for the watchdog-mirrored bring-up; add env:
#    TTDD_DHT_CAPTURE=/Users/node1/Downloads/TTDD/DraftHeadLab/capture/run1

# 5. read capture
python3 ~/Downloads/TTDD/DraftHeadLab/pipeline/harvest/read_capture.py \
  ~/Downloads/TTDD/DraftHeadLab/capture/run1.rank0.bin --out capture.jsonl
```

## Safety

- Lab binary is built to `.build/release/ttdd` inside `dht-lab-src` — it is
  NEVER copied over `bin/ttdd` or `bin/ttdd-test`.
- Capture runs use the lab binary explicitly; production binaries untouched.
- When `TTDD_DHT_CAPTURE` is unset the hook is a single nil check per token.
