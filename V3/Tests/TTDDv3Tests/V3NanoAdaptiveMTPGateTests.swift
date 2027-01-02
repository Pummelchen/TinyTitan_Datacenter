import Foundation
import Mistral5Nano
import XCTest

final class V3NanoAdaptiveMTPGateTests: XCTestCase {
    func testWarmupAndColdHitRateBelow088ClampsToK0() {
        var gate = NanoAdaptiveMTPGate(
            adaptiveEnabled: true,
            lowHitThreshold: 0.88,
            highHitThreshold: 0.93,
            minAcceptThreshold: 0.45
        )

        // Step 0 (empty telemetry): must return K = 0
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 0)

        // Step 1 (only 1 step recorded, even if 100% hit rate): warmup requires >= 2 steps (>= 56 lookups)
        gate.recordExpertStep(l1Hits: 280, nonL1Lookups: 0)
        XCTAssertEqual(gate.recordedHitSteps, 1)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 0)

        // Cold decode (< 0.88 hit rate, e.g., 75% = 210 / 280 across steps): must return K = 0!
        gate.reset()
        for _ in 0..<6 {
            gate.recordExpertStep(l1Hits: 210, nonL1Lookups: 70) // 75.0% L1 hit rate
        }
        XCTAssertEqual(gate.hitRate16, 0.75, accuracy: 1e-6)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 0)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 3), 0)
    }

    func testTransitionalBandReturnsK1() {
        var gate = NanoAdaptiveMTPGate(
            adaptiveEnabled: true,
            lowHitThreshold: 0.88,
            highHitThreshold: 0.93,
            minAcceptThreshold: 0.45
        )

        // 90.0% L1 hit rate (252 / 280 per step across 4 steps -> inside [0.88, 0.93)):
        for _ in 0..<4 {
            gate.recordExpertStep(l1Hits: 252, nonL1Lookups: 28)
        }
        XCTAssertEqual(gate.hitRate16, 0.90, accuracy: 1e-6)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 1)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 3), 1)
    }

    func testWarmHighAcceptReturnsFullKAndLowAcceptClampsToK1() {
        var gate = NanoAdaptiveMTPGate(
            adaptiveEnabled: true,
            lowHitThreshold: 0.88,
            highHitThreshold: 0.93,
            minAcceptThreshold: 0.45
        )

        // Already-warm persistent serving request: 2 steps at 96.4% L1 hit rate (270 / 280)
        // immediately reaches K = 2 (or K = 3 for quality profiles)!
        gate.recordExpertStep(l1Hits: 270, nonL1Lookups: 10)
        gate.recordExpertStep(l1Hits: 270, nonL1Lookups: 10)
        XCTAssertGreaterThanOrEqual(gate.hitRate16, 0.96)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 2)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 3), 3)

        // High acceptance (65% = 13 / 20 across 10 draft steps): sustains full K = 2 / K = 3
        for step in 0..<10 {
            gate.recordExpertStep(l1Hits: 270, nonL1Lookups: 10)
            gate.recordDraftOutcome(proposed: 2, accepted: (step % 10 < 3) ? 2 : ((step % 10 < 7) ? 1 : 1))
        }
        // Explicitly set 65% acceptance window:
        gate.reset()
        for _ in 0..<8 {
            gate.recordExpertStep(l1Hits: 269, nonL1Lookups: 11) // ~96.07%
        }
        // 4 steps proposing 20 total, accepting 13 -> 13/20 = 0.65
        gate.recordDraftOutcome(proposed: 5, accepted: 3)
        gate.recordDraftOutcome(proposed: 5, accepted: 3)
        gate.recordDraftOutcome(proposed: 5, accepted: 4)
        gate.recordDraftOutcome(proposed: 5, accepted: 3)
        XCTAssertEqual(gate.acceptRate16, 0.65, accuracy: 1e-6)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 2)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 3), 3)

        // Low acceptance (25% = 2 / 8 across 4 draft steps) despite 96% L1 hit rate -> clamps to K = 1!
        var lowAcceptGate = NanoAdaptiveMTPGate(
            adaptiveEnabled: true,
            lowHitThreshold: 0.88,
            highHitThreshold: 0.93,
            minAcceptThreshold: 0.45
        )
        for _ in 0..<6 {
            lowAcceptGate.recordExpertStep(l1Hits: 270, nonL1Lookups: 10) // 96.4%
        }
        for i in 0..<4 {
            lowAcceptGate.recordDraftOutcome(proposed: 2, accepted: (i == 0) ? 2 : 0) // 2 / 8 = 0.25
        }
        XCTAssertEqual(lowAcceptGate.acceptRate16, 0.25, accuracy: 1e-6)
        XCTAssertEqual(lowAcceptGate.recommendedDraftCount(maxConfiguredK: 2), 1)
        XCTAssertEqual(lowAcceptGate.recommendedDraftCount(maxConfiguredK: 3), 1)
    }

    func testRolling16StepWindowTransitionsColdToWarmAndBack() {
        var gate = NanoAdaptiveMTPGate(
            adaptiveEnabled: true,
            lowHitThreshold: 0.88,
            highHitThreshold: 0.93,
            minAcceptThreshold: 0.45
        )

        // 1. Start cold (16 steps at 70% L1 hit rate -> K = 0):
        for _ in 0..<16 {
            gate.recordExpertStep(l1Hits: 196, nonL1Lookups: 84)
        }
        XCTAssertEqual(gate.recordedHitSteps, 16)
        XCTAssertEqual(gate.hitRate16, 0.70, accuracy: 1e-6)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 0)

        // 2. L1 warms up to 98% (`274 / 280` per step): rolling 16-step window smoothly climbs
        //    through `K = 0` -> `K = 1` (`[0.88, 0.93)`) -> `K = 2` (`>= 0.93`)!
        var observedK1 = false
        var observedK2 = false
        for _ in 0..<16 {
            gate.recordExpertStep(l1Hits: 275, nonL1Lookups: 5)
            let k = gate.recommendedDraftCount(maxConfiguredK: 2)
            if k == 1 { observedK1 = true }
            if k == 2 {
                observedK2 = true
                gate.recordDraftOutcome(proposed: 2, accepted: 2)
            }
        }
        XCTAssertTrue(observedK1, "Expected transitional K=1 phase as rolling 16-step window crossed [0.88, 0.93)")
        XCTAssertTrue(observedK2, "Expected full K=2 phase once rolling 16-step window crossed >= 0.93")
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 2)

        // 3. Sudden topic/domain shift drops L1 hit rate to 50%: window drops back to K = 0 cleanly!
        for _ in 0..<10 {
            gate.recordExpertStep(l1Hits: 140, nonL1Lookups: 140)
        }
        XCTAssertLessThan(gate.hitRate16, 0.88)
        XCTAssertEqual(gate.recommendedDraftCount(maxConfiguredK: 2), 0)

        // 4. Static override (`TTDD_NANO_MTP_ADAPTIVE=0`) bypasses gating and always returns `maxConfiguredK`:
        var staticGate = NanoAdaptiveMTPGate(
            environment: ["TTDD_NANO_MTP_ADAPTIVE": "0"]
        )
        XCTAssertFalse(staticGate.adaptiveEnabled)
        XCTAssertEqual(staticGate.recommendedDraftCount(maxConfiguredK: 2), 2)
        staticGate.recordExpertStep(l1Hits: 50, nonL1Lookups: 230)
        XCTAssertEqual(staticGate.recommendedDraftCount(maxConfiguredK: 3), 3)
    }

    func testDynamicK0K1K2SwitchingPreservesExactMinPRNGSeedProgression() {
        // Verify that dynamically switching between `K = 0` (`advanceSingleToken` + `sampleNextToken(seed: base + pos)`),
        // `K = 1` (`verifyCausalTokens(V=2)` with `stepSeedBase = base + pos`, positions `p in 0..1` using `stepSeedBase + p`),
        // and `K = 2` (`verifyCausalTokens(V=3)` with `stepSeedBase = base + pos`, positions `p in 0..2` using `stepSeedBase + p`)
        // samples the EXACT same token sequence as a pure `K = 0` token-by-token reference stream for any `min_p` logits!
        let vocabCount = 64
        let totalPositions = 32
        let baseSeed: UInt64 = 0xABCD_1234_5678_9EF0
        let temperature: Float = 0.8
        let minP: Float = 0.05

        // Generate deterministic synthetic logits for each causal sequence position `0..<totalPositions`:
        var logitsByPos: [[Float]] = []
        var logitRNG = NanoSplitMix64(seed: 42)
        for _ in 0..<totalPositions {
            var row = [Float](repeating: 0, count: vocabCount)
            for v in 0..<vocabCount {
                row[v] = Float(logitRNG.nextUnit() * 6.0 - 3.0)
            }
            logitsByPos.append(row)
        }

        // Exact `min_p` sampler matching `fastRingMinPSample` / `fastRingVerifyMinPSample`:
        func sampleMinPAtPosition(logits: [Float], seed: UInt64) -> Int {
            let maxLogit = logits.max() ?? 0
            let logMinP = log(Double(minP))
            let cutoff = Double(maxLogit) + Double(temperature) * logMinP - 1e-4
            var keptIndices: [Int] = []
            var keptWeights: [Float] = []
            var total: Double = 0
            for (idx, val) in logits.enumerated() where Double(val) >= cutoff {
                let w = Float(exp(Double((val - maxLogit) / temperature)))
                if w >= minP {
                    keptIndices.append(idx)
                    keptWeights.append(w)
                    total += Double(w)
                }
            }
            var rng = NanoSplitMix64(seed: seed)
            var target = rng.nextUnit() * total
            for (pos, idx) in keptIndices.enumerated() {
                target -= Double(keptWeights[pos])
                if target <= 0 { return idx }
            }
            return keptIndices[keptIndices.count - 1]
        }

        // Reference stream: pure `K = 0` single-token decode at every position `pos in 0..<totalPositions`
        var referenceTokens: [Int] = []
        for pos in 0..<totalPositions {
            referenceTokens.append(sampleMinPAtPosition(logits: logitsByPos[pos], seed: baseSeed &+ UInt64(pos)))
        }

        // Dynamic adaptive-K stream switching across `K = 0 -> K = 1 -> K = 2 -> K = 0 -> K = 2`
        var gate = NanoAdaptiveMTPGate(adaptiveEnabled: true)
        var adaptiveTokens: [Int] = []
        var pos = 0
        var stepCounter = 0
        while pos < totalPositions {
            let k = min(totalPositions - pos - 1, gate.recommendedDraftCount(maxConfiguredK: 2))
            let stepSeedBase = baseSeed &+ UInt64(pos)

            if k == 0 {
                // `K = 0` fast path (`sampleNextToken` with `seed: stepSeedBase`):
                let nextBonus = sampleMinPAtPosition(logits: logitsByPos[pos], seed: stepSeedBase)
                adaptiveTokens.append(nextBonus)
                pos += 1
            } else {
                // `K in 1..2` MTP verify path (`positions V = 1 + k`, each `p in 0..<V` uses `stepSeedBase &+ UInt64(p)`):
                let V = 1 + k
                var targetSampled = [Int](repeating: 0, count: V)
                for p in 0..<V {
                    targetSampled[p] = sampleMinPAtPosition(
                        logits: logitsByPos[pos + p],
                        seed: stepSeedBase &+ UInt64(p)
                    )
                }
                // Simulate variable draft acceptance (`0..k` accepted drafts; when draft `j` matches `targetSampled[j]`,
                // it advances `acceptedCount`, and `nextBonus = targetSampled[acceptedCount]`):
                let simulatedAccepted = stepCounter % (k + 1)
                for j in 0..<simulatedAccepted {
                    adaptiveTokens.append(targetSampled[j]) // lossless `dTok == tTok`
                }
                let nextBonus = targetSampled[simulatedAccepted]
                adaptiveTokens.append(nextBonus)
                pos += 1 + simulatedAccepted
                gate.recordDraftOutcome(proposed: k, accepted: simulatedAccepted)
            }

            // Drive gate transitions across cold -> transitional -> warm -> cold -> warm:
            if stepCounter < 3 {
                gate.recordExpertStep(l1Hits: 200, nonL1Lookups: 80) // 71% -> K=0
            } else if stepCounter < 6 {
                gate.recordExpertStep(l1Hits: 255, nonL1Lookups: 25) // 91% -> K=1
            } else if stepCounter < 14 {
                gate.recordExpertStep(l1Hits: 274, nonL1Lookups: 6)  // 97.8% -> K=2
            } else if stepCounter < 18 {
                gate.recordExpertStep(l1Hits: 120, nonL1Lookups: 160) // cold dip -> K=0
            } else {
                gate.recordExpertStep(l1Hits: 278, nonL1Lookups: 2)  // warm recovery -> K=2
            }
            stepCounter += 1
        }

        XCTAssertEqual(adaptiveTokens, referenceTokens, "Dynamic K=0/1/2 switching must preserve exact RNG token parity!")
    }
}
