import Accelerate
import Foundation
import XCTest
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoCPULMHeadMicroTests: XCTestCase {
    func testCPULMHeadGEMVWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let weights = try loader.loadTopLevel(rank: rank).lmHead.weightBF16
        let rows = Mistral5NanoModelGeometry.vocabularySize
            / Mistral5NanoModelGeometry.ranks
        let cols = Mistral5NanoModelGeometry.hiddenSize
        guard weights.count == rows * cols * 2 else {
            throw NSError(domain: "shape", code: 1)
        }
        var floats = [Float](repeating: 0, count: rows * cols)
        weights.withUnsafeBytes { raw in
            let bits = raw.bindMemory(to: UInt16.self)
            floats.withUnsafeMutableBufferPointer { out in
                let workers = 8
                let rowsPer = (rows + workers - 1) / workers
                DispatchQueue.concurrentPerform(iterations: workers) { worker in
                    let start = worker * rowsPer
                    let end = min(rows, start + rowsPer)
                    guard start < end else { return }
                    for i in (start * cols)..<(end * cols) {
                        out[i] = Float(bitPattern: UInt32(bits[i]) << 16)
                    }
                }
            }
        }
        let input = (0..<cols).map { Float(($0 % 101) - 50) / 97.0 }
        func logits() -> [Float] {
            var result = [Float](repeating: 0, count: rows)
            input.withUnsafeBufferPointer { x in
                floats.withUnsafeBufferPointer { w in
                    result.withUnsafeMutableBufferPointer { out in
                        let workers = 8
                        let rowsPer = (rows + workers - 1) / workers
                        DispatchQueue.concurrentPerform(iterations: workers) { worker in
                            let start = worker * rowsPer
                            let end = min(rows, start + rowsPer)
                            guard start < end, let xBase = x.baseAddress,
                                let wBase = w.baseAddress, let outBase = out.baseAddress
                            else { return }
                            for row in start..<end {
                                var dot: Float = 0
                                vDSP_dotpr(
                                    wBase + row * cols, 1, xBase, 1,
                                    &dot, vDSP_Length(cols))
                                outBase[row] = dot
                            }
                        }
                    }
                }
            }
            return result
        }
        _ = logits()
        let start = Date()
        let reps = 5
        var out: [Float] = []
        for _ in 0..<reps { out = logits() }
        let seconds = Date().timeIntervalSince(start) / Double(reps)
        var best = 0
        for i in 1..<out.count where out[i] > out[best] { best = i }
        print("MISTRAL_CPU_LMHEAD seconds=\(seconds) best=\(best) workers=8")
        XCTAssertGreaterThan(seconds, 0)
    }
}
