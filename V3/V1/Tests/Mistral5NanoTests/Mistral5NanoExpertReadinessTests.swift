import Foundation
import XCTest
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoExpertReadinessTests: XCTestCase {
    private final class LockedTimes: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [Double]

        init(count: Int) {
            self.values = [Double](repeating: 0, count: count)
        }

        func store(_ index: Int, _ elapsed: Double) {
            lock.lock()
            values[index] = elapsed
            lock.unlock()
        }

        func sortedSnapshot() -> [Double] {
            lock.lock()
            defer { lock.unlock() }
            return values.sorted()
        }
    }

    func testFirstHalfReadinessWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let blocks = geometry.blocks.filter { block in
            if case .moe = block.ffn { return true }
            return false
        }
        var firstHalfMs: [Double] = []
        var allMs: [Double] = []
        for block in blocks {
            let ids = (0..<10).map { (block.block + $0 * 37) % 512 }
            let completion = LockedTimes(count: 10)
            let start = Date()
            DispatchQueue.concurrentPerform(iterations: 10) { index in
                _ = try? reader.readExpertRecord(
                    kind: .routed, block: block.block, expert: ids[index])
                let elapsed = Date().timeIntervalSince(start)
                completion.store(index, elapsed)
            }
            let sorted = completion.sortedSnapshot()
            firstHalfMs.append(sorted[4] * 1000)
            allMs.append(sorted[9] * 1000)
        }
        func median(_ values: [Double]) -> Double {
            let sorted = values.sorted()
            return sorted[sorted.count / 2]
        }
        let first = median(firstHalfMs)
        let all = median(allMs)
        print("MISTRAL_READINESS first5_ms=\(first) all10_ms=\(all) gap_ms=\(all - first)")
        XCTAssertGreaterThan(all, 0)
    }
}
