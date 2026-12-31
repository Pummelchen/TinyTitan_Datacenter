import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend

final class Mistral5NanoKVCacheTests: XCTestCase {
    func testMemoryAndFileStoresReturnSelectedRows() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let file = try Mistral5NanoFileKVCacheStorage(
            url: directory.appendingPathComponent("kv.bin"), maximumRows: 8)
        let memory = Mistral5NanoMemoryKVCacheStorage()
        var rows: [(keys: Data, values: Data)] = []
        for index in 0..<5 {
            var keyBytes = [UInt8](repeating: 0, count: 512)
            var valueBytes = [UInt8](repeating: 0, count: 512)
            for byte in 0..<512 {
                keyBytes[byte] = UInt8((index * 17 + byte) % 251)
                valueBytes[byte] = UInt8((index * 29 + byte * 3) % 251)
            }
            let key = Data(keyBytes)
            let value = Data(valueBytes)
            try file.append(keyBF16: key, valueBF16: value)
            try memory.append(keyBF16: key, valueBF16: value)
            rows.append((key, value))
        }
        XCTAssertEqual(file.count, 5)
        XCTAssertEqual(memory.count, 5)
        for store in [AnyMistral5NanoKVCache(file), AnyMistral5NanoKVCache(memory)] {
            let selected = try store.read([4, 1, 1, 0])
            XCTAssertEqual(selected.keys, rows[4].keys + rows[1].keys
                + rows[1].keys + rows[0].keys)
            XCTAssertEqual(selected.values, rows[4].values + rows[1].values
                + rows[1].values + rows[0].values)
            store.reset()
            XCTAssertEqual(store.count, 0)
            XCTAssertThrowsError(try store.read([0]))
            try store.append(keyBF16: rows[0].keys, valueBF16: rows[0].values)
            try store.append(keyBF16: rows[1].keys, valueBF16: rows[1].values)
            let contiguous = try store.read([0, 1])
            XCTAssertEqual(contiguous.keys, rows[0].keys + rows[1].keys)
            XCTAssertEqual(contiguous.values, rows[0].values + rows[1].values)
            XCTAssertThrowsError(try store.read([0, 99]))
            XCTAssertThrowsError(try store.read([-1]))
            store.reset()
        }
    }

    func testFileBackedSparseAttentionMatchesMemory() throws {
        let context = try MetalContext()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let memory = try Mistral5NanoSparseAttention(context: context)
        let file = try Mistral5NanoSparseAttention(
            context: context,
            kvStorage: Mistral5NanoFileKVCacheStorage(
                url: directory.appendingPathComponent("layer.kv")))
        for row in 0..<6 {
            let key = (0..<256).map { Float(($0 + row * 7) % 53) / 31 }
            let value = (0..<256).map { Float(($0 * 3 + row * 11) % 47) / 29 }
            try memory.appendKeyValue(key: key, value: value)
            try file.appendKeyValue(key: key, value: value)
        }
        XCTAssertEqual(memory.cachedTokenCount, 6)
        XCTAssertEqual(file.cachedTokenCount, 6)
        let query = (0..<1024).map { Float(($0 * 13) % 37) / 23 }
        let indices = [5, 1, 3]
        let expected = try memory.partialAttention(
            query: query, localIndices: indices)
        let actual = try file.partialAttention(
            query: query, localIndices: indices)
        XCTAssertEqual(actual.attended.count, 1024)
        XCTAssertEqual(actual.lse.count, 4)
        for index in 0..<1024 {
            XCTAssertEqual(
                actual.attended[index], expected.attended[index],
                accuracy: 0.0001)
        }
        for index in 0..<4 {
            XCTAssertEqual(actual.lse[index], expected.lse[index], accuracy: 0.0001)
        }
    }
}

private struct AnyMistral5NanoKVCache {
    private let countClosure: () -> Int
    private let readClosure: ([Int]) throws -> (keys: Data, values: Data)
    private let resetClosure: () -> Void
    private let appendClosure: (Data, Data) throws -> Void

    init(_ storage: any Mistral5NanoKVCacheStorage) {
        countClosure = { storage.count }
        readClosure = { try storage.readRows($0) }
        resetClosure = { storage.reset() }
        appendClosure = { try storage.append(keyBF16: $0, valueBF16: $1) }
    }

    var count: Int { countClosure() }
    func read(_ indices: [Int]) throws -> (keys: Data, values: Data) {
        try readClosure(indices)
    }
    func reset() { resetClosure() }
    func append(keyBF16: Data, valueBF16: Data) throws {
        try appendClosure(keyBF16, valueBF16)
    }
}
