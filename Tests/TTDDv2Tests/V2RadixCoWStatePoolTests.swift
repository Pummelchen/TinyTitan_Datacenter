import Foundation
import TTDDv2
import XCTest

final class V2RadixCoWStatePoolTests: XCTestCase {
    func test16Session8800TokenPrefixForkLatencyAnd40500TokenZeroSSDReads() throws {
        let pool = V2RadixCoWStatePool(arena: nil)

        // 1. Verify MTP circular sliding-sink slot bounds (`<= 2,936,012 B`)
        XCTAssertLessThanOrEqual(V2RadixCoWStatePool.mtpKVPoolBytes, 2_936_012)
        XCTAssertEqual(V2RadixCoWStatePool.mtpCommittedSlot(forPosition: 0), 0)
        XCTAssertEqual(V2RadixCoWStatePool.mtpCommittedSlot(forPosition: 63), 63)
        XCTAssertEqual(V2RadixCoWStatePool.mtpCommittedSlot(forPosition: 64), 64)
        XCTAssertEqual(V2RadixCoWStatePool.mtpCommittedSlot(forPosition: 64 + 192), 64)
        XCTAssertEqual(V2RadixCoWStatePool.mtpCommittedSlot(forPosition: 1_000_000), 64 + ((1_000_000 - 64) % 192))

        // 2. Populate Session 0 with an 8,800-token shared codebase prefix (`137` full 64-tok pages + `32`-tok partial tail)
        try pool.openSession(0)
        let sharedPrefix = (0..<8_800).map { ($0 * 37 + 101) & 65_535 }
        try pool.appendTokens(sessionID: 0, tokens: sharedPrefix)
        XCTAssertEqual(pool.sessionView(0).tokenLength, 8_800)

        // Fork Session 0 across all 15 sibling sessions (`1..15` = 16 total active sessions) in `<= 1.50 ms`!
        let tFork0 = DispatchTime.now().uptimeNanoseconds
        for s in 1..<16 {
            try pool.forkSession(from: 0, to: s)
        }
        let forkMs = Double(DispatchTime.now().uptimeNanoseconds - tFork0) / 1_000_000.0
        XCTAssertLessThanOrEqual(forkMs, 1.50)

        // Physical allocated tokens after 16x 8,800-token fork MUST still be 8,800 (`0` duplicated KV bytes!)
        XCTAssertEqual(pool.physicalAllocatedTokens, 8_800)

        // Append divergent token to Session 1 -> verifies CoW clone of ONLY the 32-token partial tail page!
        try pool.appendTokens(sessionID: 1, tokens: [42_001])
        XCTAssertEqual(pool.sessionView(0).tokenLength, 8_800)
        XCTAssertEqual(pool.sessionView(1).tokenLength, 8_801)
        XCTAssertEqual(pool.physicalAllocatedTokens, 8_800 + 33)

        // Close sessions 1..15 before running the 4-session 40,500-physical-token allocation test
        for s in 0..<16 {
            try pool.closeSession(s)
        }
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)

        // 3. 40,500-physical-token 4-session allocation test (`4 x 10,125` unique unshared tokens = `40,500` physical tokens,
        //    plus extending to `52,000` tokens to exercise `q8 -> q4` Tier-2 dynamic compaction!)
        for s in 0..<4 {
            try pool.openSession(s)
            let uniqueSeq = (0..<10_125).map { s * 20_000 + $0 }
            try pool.appendTokens(sessionID: s, tokens: uniqueSeq)
        }
        XCTAssertEqual(pool.physicalAllocatedTokens, 40_500)
        XCTAssertEqual(pool.kvSSDReads, 0)
        XCTAssertEqual(pool.indexerSSDReads, 0)

        // Promote Session 0's active top-2,048 (`32` pages) window back into Tier-1 IOGPU
        let s0Pages = Array(pool.sessionView(0).logicalPageIDs.prefix(32))
        let promotedSlots = try pool.ensurePagesInTier1IOGPU(logicalPageIDs: s0Pages)
        XCTAssertEqual(promotedSlots.count, 32)

        // Also test dynamic Tier-2 `q4Group64` expansion past `43,000` up to `52,000` physical tokens (`0` SSD reads!)
        for s in 0..<4 {
            let extra = (0..<2_875).map { 100_000 + s * 10_000 + $0 }
            try pool.appendTokens(sessionID: s, tokens: extra)
        }
        XCTAssertEqual(pool.physicalAllocatedTokens, 52_000)
        XCTAssertGreaterThan(pool.tier2Q4Compactions, 0)
        XCTAssertEqual(pool.kvSSDReads, 0)
        XCTAssertEqual(pool.indexerSSDReads, 0)

        // Verify speculative Tree-GDP scratch pool (`36` slots)
        let gdpScratch = try pool.acquireSpeculativeGDPSlots(count: 16)
        XCTAssertEqual(gdpScratch.count, 16)
        pool.releaseSpeculativeGDPSlots(gdpScratch)

        V2Trace.emit([
            "task": "V2-M1.3",
            "fork_16x_8800_ms": Double(String(format: "%.4f", forkMs)) ?? forkMs,
            "physical_tokens_tested": 52_000,
            "kv_ssd_reads": pool.kvSSDReads,
            "indexer_ssd_reads": pool.indexerSSDReads,
            "mtp_kv_bytes": V2RadixCoWStatePool.mtpKVPoolBytes
        ])
    }
}
