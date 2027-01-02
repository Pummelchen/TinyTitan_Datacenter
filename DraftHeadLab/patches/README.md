# patches/ — DHT-05 capture patch (side-project lab build, `DHT2` self-contained format)

Additive, env-gated trace capture for the draft-head training project. **Not
committed to `V3/Sources` on main** — this patch lives in `DraftHeadLab/patches/`
and is applied only in the isolated `dht-lab-src` lab build on `node1`, producing
`~/Downloads/TTDD/ttdd-dht-lab` across `node1`–`node4`.

## Files

- `NanoDHTCapture.swift` — copy into `V3/Sources/Mistral5Nano/`.
  Env-gated singleton (`TTDD_DHT_CAPTURE=<prefix>`); when unset, zero overhead.
  Supports `TTDD_DHT_CAPTURE_PREFILL=0|1` (default `1`) and `TTDD_DHT_CAPTURE_DECODE=0|1` (default `1`).
- `dht05-hook.patch` — unified diff against `V3/Sources/Mistral5Nano/NanoDistributedBackend.swift`
  and `V3/Sources/Mistral5Nano/NanoMultiSessionEngine.swift`, instrumenting **both**
  single-stream (`prefill` / `advancePrefillChunk` / `advancePrefillSuperChunk` / `sampleNextToken`)
  **and** the active default `continuous-four` serving engine (`prefillSlotChunk` /
  `prefillSlotSuperChunk` / `sampleSlotInitialToken` / `stepMultiSessionDecodeWithContinuation` across `D = 1..4` slots!).

## `DHT2` Capture Semantics (BUG-01 + BUG-03 Fix)

Why the original `dht05-prefill-hook.patch` captured zero prefill records:
1. `ttdd serve --engine mistral` runs `continuous-four` (`NanoMultiSessionEngine.prefillSlotChunk` / `prefillSlotSuperChunk`), NOT single-stream `NanoDistributedBackend.advancePrefillChunk`.
2. Even in single-stream, the old hook was placed inside `if allowMTP, let mtp = mtpDraftEngine`, which is skipped when `TTDD_NANO_MTP=0`.
3. Pairing raw corpus prompt token `tokens[t + 1]` as the supervision target violates the §16-B supervision rule (verification checks the **target model's** `argmax(lm_head * hidden_t)`, not the corpus author's next token).

In `DHT2`, prefill tiles `V = 4` wide-stream vectors at a time through `wideRead + lmHead` (`batch4_fast`) + 1-hop `allGatherRaw` distributed argmax, and multi-slot decode tracks per-slot trailing hidden states `prevBySlot[slotID]` so concurrent `D = 1..4` sessions never cross-contaminate adjacent records!

Binary format (`12,304 B/record`):
- Header: `"DHT2"` (4 B) + `UInt32` LE `hiddenSize` (`3072`)
- Record: `UInt64` LE `eaglePosition` (`p - 1`), `Int32` LE `inputTokenID` (`token_p`),
  `Int32` LE `targetArgmaxID` (`argmax(lm_head * hidden_p)`), `Float32` `hidden[3072]` (`hidden_{p-1}`)
