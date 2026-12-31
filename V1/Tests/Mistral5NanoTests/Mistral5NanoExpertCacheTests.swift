import Foundation
import XCTest
@testable import Mistral5Nano

final class Mistral5NanoExpertCacheTests: XCTestCase {
    func testPerBlockLRUEvictionAndHits() throws {
        var calls = 0
        let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 2) {
            block, expert in
            calls += 1
            return Data([UInt8(block), UInt8(expert)])
        }
        let sequence = [
            (0, 1), (0, 1), (0, 2), (0, 3), (0, 2), (0, 1), (1, 1),
        ]
        for (block, expert) in sequence {
            let record = try cache.record(block: block, expert: expert)
            XCTAssertEqual(record, Data([UInt8(block), UInt8(expert)]))
        }
        // Misses: (0,1), (0,2), (0,3), evicted (0,1), and (1,1).
        XCTAssertEqual(calls, 5)
        XCTAssertEqual(cache.cachedRecordCount, 3)
        cache.clear()
        XCTAssertEqual(cache.cachedRecordCount, 0)
        _ = try cache.record(block: 0, expert: 1)
        XCTAssertEqual(calls, 6)
    }
}
