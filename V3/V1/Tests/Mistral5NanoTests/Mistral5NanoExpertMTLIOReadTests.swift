import Foundation
import Metal
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoExpertMTLIOReadTests: XCTestCase {
    func testMTLIOExpertRecordReadWhenAvailable() throws {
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
        let ids: [(block: Int, expert: Int)] = blocks.flatMap { block in
            (0..<10).map { (block.block, (block.block + $0 * 17) % 512) }
        }
        let locations = try ids.map {
            try reader.expertRecordLocation(
                kind: .routed, block: $0.block, expert: $0.expert)
        }
        guard let first = locations.first else { return }
        let recordBytes = first.length
        let context = try MetalContext()
        let device = context.device
        let descriptor = MTLIOCommandQueueDescriptor()
        descriptor.type = .concurrent
        descriptor.priority = .high
        guard let ioQueue = try? device.makeIOCommandQueue(descriptor: descriptor),
            let handle = try? device.makeIOFileHandle(url: first.url)
        else {
            throw XCTSkip("MTLIO unavailable")
        }
        let buffers = ids.map { _ in
            device.makeBuffer(length: recordBytes, options: .storageModePrivate)!
        }
        func load(blocked: Bool) throws {
            if blocked {
                for blockStart in stride(from: 0, to: ids.count, by: 10) {
                    let command = ioQueue.makeCommandBuffer()
                    for index in blockStart..<min(blockStart + 10, ids.count) {
                        let location = locations[index]
                        command.load(
                            buffers[index], offset: 0, size: recordBytes,
                            sourceHandle: handle,
                            sourceHandleOffset: Int(location.offset))
                    }
                    command.commit()
                    command.waitUntilCompleted()
                    guard command.status == .complete else {
                        throw NSError(domain: "mtlio", code: 1)
                    }
                }
            } else {
                let command = ioQueue.makeCommandBuffer()
                for (index, location) in locations.enumerated() {
                    command.load(
                        buffers[index], offset: 0, size: recordBytes,
                        sourceHandle: handle,
                        sourceHandleOffset: Int(location.offset))
                }
                command.commit()
                command.waitUntilCompleted()
                guard command.status == .complete else {
                    throw NSError(domain: "mtlio", code: 2)
                }
            }
        }
        try load(blocked: false)
        let reps = 4
        func measure(_ body: () throws -> Void) rethrows -> Double {
            let start = Date()
            for _ in 0..<reps { try body() }
            return Date().timeIntervalSince(start) / Double(reps)
        }
        let all = try measure { try load(blocked: false) }
        let blocksTime = try measure { try load(blocked: true) }
        print("MISTRAL_MTLIO_READ all=\(all) perBlock=\(blocksTime) records=\(ids.count)")
        XCTAssertGreaterThan(all, 0)
    }
}
