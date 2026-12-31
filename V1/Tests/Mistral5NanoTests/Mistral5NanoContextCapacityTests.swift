import Foundation
import Metal
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoContextCapacityTests: XCTestCase {
    func testOneMillionContextDCPMapping() {
        let contextLength = Mistral5NanoModelGeometry.contextLength
        XCTAssertEqual(contextLength, 1_048_576)
        let rowsPerRank = contextLength / Mistral5NanoDCP.worldSize
        XCTAssertEqual(rowsPerRank, 262_144)
        for position in [0, rowsPerRank, contextLength - 1] {
            let owner = position % Mistral5NanoDCP.worldSize
            let localIndex = position / Mistral5NanoDCP.worldSize
            XCTAssertTrue(Mistral5NanoDCP.owns(
                position: position, rank: owner,
                worldSize: Mistral5NanoDCP.worldSize))
            XCTAssertEqual(Mistral5NanoDCP.localIndex(
                of: position, worldSize: Mistral5NanoDCP.worldSize), localIndex)
            XCTAssertEqual(Mistral5NanoDCP.globalPosition(
                localIndex: localIndex, rank: owner,
                worldSize: Mistral5NanoDCP.worldSize), position)
        }
    }

    func testNanoSessionStateDefaultsToOneMillionContext() throws {
        guard let root = ProcessInfo.processInfo.environment["MISTRAL5NANO_PACKAGE_ROOT"], !root.isEmpty else {
            throw XCTSkip("Set MISTRAL5NANO_PACKAGE_ROOT to run the Nano session default-context test")
        }
        let reader = try Mistral5NanoPackageReader(rootDirectory: URL(fileURLWithPath: root), rank: 0)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let context = try MetalContext()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let state = try NanoSessionState(
            device: context.device, geometry: geometry, rank: 0, worldSize: 4,
            kvDirectory: directory, context: context)
        XCTAssertEqual(state.contextLimit, 1_048_576)
    }

    func testIndexerReserveSlotAndGPUPacking() throws {
        let context = try MetalContext()
        let storage = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: 5, initialCapacity: 2)
        for row in 0..<5 {
            XCTAssertEqual(try storage.reserveSlot(), row)
        }
        XCTAssertEqual(storage.count, 5)
        XCTAssertThrowsError(try storage.reserveSlot())

        let packed = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: 5, initialCapacity: 2)
        let round = try Mistral5NanoBF16RoundKernel()
        let key = (0..<128).map { index in
            Float((index * 37) % 101 - 50) / 47.0
        }
        guard let inputBuffer = context.device.makeBuffer(
            bytes: key, length: key.count * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer()
        else {
            XCTFail("cannot allocate packing buffers")
            return
        }
        let row = try packed.reserveSlot()
        try round.encodePack(
            input: inputBuffer, output: packed.bf16Buffer,
            outputOffset: row * 128 * 2, count: 128, command: command)
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        let pointer = packed.bf16Buffer.contents().bindMemory(
            to: UInt16.self, capacity: 128)
        for index in 0..<128 {
            XCTAssertEqual(pointer[index], BF16.fromFloat(key[index]))
        }
    }
}
