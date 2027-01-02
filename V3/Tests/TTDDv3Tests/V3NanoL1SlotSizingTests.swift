import Darwin
import Foundation
import Mistral5Nano
import XCTest

final class V3NanoL1SlotSizingTests: XCTestCase {
    private func withEnv<T>(_ overrides: [String: String?], _ body: () throws -> T) rethrows -> T {
        var previous: [String: String?] = [:]
        for (k, v) in overrides {
            previous[k] = ProcessInfo.processInfo.environment[k]
            if let v {
                setenv(k, v, 1)
            } else {
                unsetenv(k)
            }
        }
        defer {
            for (k, old) in previous {
                if let old {
                    setenv(k, old, 1)
                } else {
                    unsetenv(k)
                }
            }
        }
        return try body()
    }

    func testTwoSessionDefaultUnlocks2256WiredL1SlotsVsLegacy2048() {
        withEnv(["TTDD_NANO_TWO_SESSION_L1_BASE": nil, "TTDD_NANO_SHARED_KV_L1_SLOTS": nil]) {
            let lossless = NanoQualityLossProfile.forTier(0, kvOverride: .q8Group64)

            // 1-session (`single-stream`, `shardDown=true`, `q8Group64`, `expandHotKV=true`, `enableMTP=false`):
            // `2,208 + 16 = 2,224`
            let oneSession = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: false,
                maxSessions: 1,
                sharedKV: false,
                shardDown: true,
                shardUp: false,
                qualityProfile: lossless,
                kvMode: .q8Group64,
                expandHotKV: true,
                enableMTP: false
            )
            XCTAssertEqual(oneSession, 2_224)

            // 2-session (`enableMultiSessionSlots=true`, `maxSessions=2`, `0%`, `q8Group64`, `expandHotKV=true`):
            // `2,200 (twoSessionBase) + 16 (shardDown) + 40 (q8 expanded hot) = 2,256` (+208 slots over legacy 2,048!)
            let twoSession = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: true,
                maxSessions: 2,
                sharedKV: false,
                shardDown: true,
                shardUp: false,
                qualityProfile: lossless,
                kvMode: .q8Group64,
                expandHotKV: true,
                enableMTP: false
            )
            XCTAssertEqual(twoSession, 2_256)
            XCTAssertGreaterThan(twoSession, 2_048)

            // 4-session (`enableMultiSessionSlots=true`, `maxSessions=4`, `0%`, `q8Group64`, `expandHotKV=true`):
            // `(2,208 - 96) + 40 = 2,152` (or `2,184` when `expandHotKV=false`)
            let fourSessionExpanded = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: true,
                maxSessions: 4,
                sharedKV: false,
                shardDown: true,
                shardUp: false,
                qualityProfile: lossless,
                kvMode: .q8Group64,
                expandHotKV: true,
                enableMTP: false
            )
            XCTAssertEqual(fourSessionExpanded, 2_152)

            let fourSessionCompact = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: true,
                maxSessions: 4,
                sharedKV: false,
                shardDown: true,
                shardUp: false,
                qualityProfile: lossless,
                kvMode: .q8Group64,
                expandHotKV: false,
                enableMTP: false
            )
            XCTAssertEqual(fourSessionCompact, 2_184)
        }
    }

    func testSharedKVProfileAlwaysCapsAt2048() {
        withEnv(["TTDD_NANO_SHARED_KV_L1_SLOTS": nil]) {
            let tier0 = NanoQualityLossProfile.forTier(0, kvOverride: .q8Group64)
            let tier2 = NanoQualityLossProfile.forTier(2, kvOverride: .q8Group64)

            for maxSessions in [1, 2, 4] {
                let l1Tier0 = NanoDistributedBackend.resolvedDefaultL1Slots(
                    enableMultiSessionSlots: maxSessions > 1,
                    maxSessions: maxSessions,
                    sharedKV: true,
                    shardDown: true,
                    shardUp: false,
                    qualityProfile: tier0,
                    kvMode: .q8Group64,
                    expandHotKV: false,
                    enableMTP: false
                )
                XCTAssertEqual(l1Tier0, 2_048, "sharedKV must cap \(maxSessions)-session tier 0 at 2,048")

                let l1Tier2 = NanoDistributedBackend.resolvedDefaultL1Slots(
                    enableMultiSessionSlots: maxSessions > 1,
                    maxSessions: maxSessions,
                    sharedKV: true,
                    shardDown: true,
                    shardUp: true,
                    qualityProfile: tier2,
                    kvMode: .q8Group64,
                    expandHotKV: false,
                    enableMTP: false
                )
                XCTAssertEqual(l1Tier2, 2_048, "sharedKV must cap \(maxSessions)-session tier 2 at 2,048")
            }
        }
    }

    func testQualityLossQ8TrunkBonusAndShardScalingAndMTPIsolationGuarantee() {
        withEnv(["TTDD_NANO_TWO_SESSION_L1_BASE": nil]) {
            let tier0 = NanoQualityLossProfile.forTier(0, kvOverride: .q8Group64)
            let tier1 = NanoQualityLossProfile.forTier(1, kvOverride: .q8Group64) // +576 Q8 bonus
            let tier2 = NanoQualityLossProfile.forTier(2, kvOverride: .q8Group64) // +1,184 Q8 bonus

            // 2-session Q8 trunk scaling (`enableMTP=false`):
            let twoS0 = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: true, maxSessions: 2, sharedKV: false,
                shardDown: true, shardUp: false, qualityProfile: tier0,
                kvMode: .q8Group64, expandHotKV: true, enableMTP: false
            )
            let twoS1 = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: true, maxSessions: 2, sharedKV: false,
                shardDown: true, shardUp: false, qualityProfile: tier1,
                kvMode: .q8Group64, expandHotKV: true, enableMTP: false
            )
            let twoS2 = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: true, maxSessions: 2, sharedKV: false,
                shardDown: true, shardUp: false, qualityProfile: tier2,
                kvMode: .q8Group64, expandHotKV: true, enableMTP: false
            )
            XCTAssertEqual(twoS1 - twoS0, 576)
            XCTAssertEqual(twoS2 - twoS0, 1_184)

            // `shardUp=true` adds `+64` slots (`2,272 - 2,208`):
            let twoShardUp = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: true, maxSessions: 2, sharedKV: false,
                shardDown: true, shardUp: true, qualityProfile: tier0,
                kvMode: .q8Group64, expandHotKV: true, enableMTP: false
            )
            XCTAssertEqual(twoShardUp, twoS0 + 64)

            // When `enableMTP == true` on 1-session and 2-session profiles, main routed L1 (`total - isolatedMTP`)
            // stays `>= 2,144` alongside `mtpCache` (`160` at tier 0/1, `224` at tier 2):
            for sessions in [1, 2] {
                let total0 = NanoDistributedBackend.resolvedDefaultL1Slots(
                    enableMultiSessionSlots: sessions > 1, maxSessions: sessions, sharedKV: false,
                    shardDown: true, shardUp: false, qualityProfile: tier0,
                    kvMode: .q8Group64, expandHotKV: true, enableMTP: true
                )
                XCTAssertGreaterThanOrEqual(
                    total0 - NanoExpertResidency.defaultMTPIsolatedSlots, 2_144,
                    "\(sessions)-session tier-0 MTP main routed L1 must stay >= 2,144"
                )

                let total1 = NanoDistributedBackend.resolvedDefaultL1Slots(
                    enableMultiSessionSlots: sessions > 1, maxSessions: sessions, sharedKV: false,
                    shardDown: true, shardUp: false, qualityProfile: tier1,
                    kvMode: .q8Group64, expandHotKV: true, enableMTP: true
                )
                XCTAssertGreaterThanOrEqual(
                    total1 - NanoExpertResidency.defaultMTPIsolatedSlots, 2_144,
                    "\(sessions)-session tier-1 MTP main routed L1 must stay >= 2,144"
                )
                if sessions == 2 {
                    // 2-session tier-1 MTP reserves `-384` multi-session MTP headroom (`2,448` total) for 8 GB zero-swap boot:
                    XCTAssertEqual(total1, 2_448)
                }

                let total2 = NanoDistributedBackend.resolvedDefaultL1Slots(
                    enableMultiSessionSlots: sessions > 1, maxSessions: sessions, sharedKV: false,
                    shardDown: true, shardUp: false, qualityProfile: tier2,
                    kvMode: .q8Group64, expandHotKV: true, enableMTP: true
                )
                XCTAssertGreaterThanOrEqual(
                    total2 - 224, 2_144,
                    "\(sessions)-session tier-2 MTP main routed L1 must stay >= 2,144"
                )
            }
        }

        // Verify `TTDD_NANO_TWO_SESSION_L1_BASE` runtime tuning override:
        withEnv(["TTDD_NANO_TWO_SESSION_L1_BASE": "2160"]) {
            let tier0 = NanoQualityLossProfile.forTier(0, kvOverride: .q8Group64)
            let overridden = NanoDistributedBackend.resolvedDefaultL1Slots(
                enableMultiSessionSlots: true, maxSessions: 2, sharedKV: false,
                shardDown: true, shardUp: false, qualityProfile: tier0,
                kvMode: .q8Group64, expandHotKV: true, enableMTP: false
            )
            XCTAssertEqual(overridden, 2_160 + 16 + 40)
        }
    }
}
