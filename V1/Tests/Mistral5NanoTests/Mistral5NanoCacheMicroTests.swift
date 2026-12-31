import Foundation
import XCTest
@testable import Mistral5Nano

final class Mistral5NanoCacheMicroTests: XCTestCase {
    func testCacheHitAndDataMicrobenchmark() {
        let record = Data(repeating: 7, count: 835_584)
        let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 16) { _, _ in record }
        for _ in 0..<10 { _ = try! cache.record(block: 3, expert: 1) }
        let hits = 280
        let start = Date()
        var checksum = 0
        for _ in 0..<hits {
            let data = try! cache.record(block: 3, expert: 1)
            checksum &+= data.count
        }
        let cacheSeconds = Date().timeIntervalSince(start)
        let start2 = Date()
        var retain: [Data] = []
        for _ in 0..<hits {
            let pointer = UnsafeMutableRawPointer.allocate(byteCount: 835_584, alignment: 16384)
            let data = Data(bytesNoCopy: pointer, count: 835_584, deallocator: .custom { p, _ in p.deallocate() })
            retain.append(data)
        }
        let dataSeconds = Date().timeIntervalSince(start2)
        retain.removeAll()
        print("MISTRAL_CACHE_MICRO hits=\(hits) cache=\(cacheSeconds) data=\(dataSeconds) checksum=\(checksum)")
        XCTAssertGreaterThan(cacheSeconds, 0)
    }
}
