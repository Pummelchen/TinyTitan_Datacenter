import Foundation
import Metal
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoPrivateWeightTests: XCTestCase {
    func testPrivateWeightGEMVWhenAvailable() throws {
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
        let top = try loader.loadTopLevel(rank: rank)
        let data = top.lmHead.weightBF16
        let context = try MetalContext()
        let device = context.device
        let pageSize = Int(getpagesize())
        let base = data.withUnsafeBytes { $0.baseAddress.map { Int(bitPattern: $0) } }!
        guard base % pageSize == 0 else {
            throw NSError(domain: "alignment", code: 1)
        }
        let shared = device.makeBuffer(
            bytesNoCopy: UnsafeMutableRawPointer(bitPattern: base)!,
            length: data.count, options: .storageModeShared, deallocator: nil)!
        let columns = 3072
        let input = (0..<columns).map { Float(($0 % 97) - 48) / 113.0 }
        let inputBuffer = device.makeBuffer(
            bytes: input, length: input.count * 4, options: .storageModeShared)!
        let outputBuffer = device.makeBuffer(
            length: 65536 * 4, options: .storageModeShared)!

        func runGEMV(
            weights: MTLBuffer, rows: Int
        ) throws -> Double {
            let reps = rows == 3072 ? 10 : 4
            _ = try once(weights: weights, rows: rows)
            let start = Date()
            for _ in 0..<reps {
                _ = try once(weights: weights, rows: rows)
            }
            return Date().timeIntervalSince(start) / Double(reps)
        }
        func once(weights: MTLBuffer, rows: Int) throws -> Double {
            guard let command = context.commandQueue.makeCommandBuffer() else {
                throw NSError(domain: "command", code: 1)
            }
            try MetalOps.encodeBF16GEMV(
                context: context, commandBuffer: command,
                weights: weights, x: inputBuffer, y: outputBuffer,
                rows: rows, cols: columns)
            try Mistral5NanoCommandWait.commitAndSpin(
                command, context: context, failure: "private weight GEMV")
            return 0
        }
        let gdpRows = 3072
        let gdpBytes = gdpRows * columns * 2
        let gdpShared = device.makeBuffer(
            bytesNoCopy: UnsafeMutableRawPointer(bitPattern: base)!,
            length: gdpBytes, options: .storageModeShared, deallocator: nil)!
        let gdpPrivate = device.makeBuffer(
            length: gdpBytes, options: .storageModePrivate)!
        let blitCommand = context.commandQueue.makeCommandBuffer()!
        let blit = blitCommand.makeBlitCommandEncoder()!
        blit.copy(from: gdpShared, sourceOffset: 0, to: gdpPrivate,
                  destinationOffset: 0, size: gdpBytes)
        blit.endEncoding(); blitCommand.commit(); blitCommand.waitUntilCompleted()
        let gdpSharedTime = try runGEMV(weights: gdpShared, rows: gdpRows)
        let gdpPrivateTime = try runGEMV(weights: gdpPrivate, rows: gdpRows)
        let lmPrivate = device.makeBuffer(
            length: data.count, options: .storageModePrivate)!
        let lmBlitCommand = context.commandQueue.makeCommandBuffer()!
        let lmBlit = lmBlitCommand.makeBlitCommandEncoder()!
        lmBlit.copy(from: shared, sourceOffset: 0, to: lmPrivate,
                    destinationOffset: 0, size: data.count)
        lmBlit.endEncoding(); lmBlitCommand.commit(); lmBlitCommand.waitUntilCompleted()
        let lmSharedTime = try runGEMV(weights: shared, rows: 65536)
        let lmPrivateTime = try runGEMV(weights: lmPrivate, rows: 65536)
        print("MISTRAL_PRIVATE_WEIGHT gdp_shared=\(gdpSharedTime) gdp_private=\(gdpPrivateTime) lm_shared=\(lmSharedTime) lm_private=\(lmPrivateTime)")
        XCTAssertGreaterThan(gdpSharedTime, 0)
    }
}
