import Compression
import Foundation
import XCTest
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoLZMESHCompressionTests: XCTestCase {
    private struct Algorithm {
        let name: String
        let value: compression_algorithm
    }

    func testExpertRecordCompressionWhenAvailable() throws {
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
        let ids: [(Int, Int)] = blocks.flatMap { block in
            (0..<2).map { (block.block, ($0 * 137 + block.block) % 512) }
        }
        let records = try ids.map {
            try reader.readExpertRecord(kind: .routed, block: $0.0, expert: $0.1)
        }
        let original = records.reduce(0) { $0 + $1.count }
        let algorithms: [Algorithm] = [
            Algorithm(name: "lz4", value: compression_algorithm(rawValue: 0x100)),
            Algorithm(name: "zlib", value: compression_algorithm(rawValue: 0x205)),
            Algorithm(name: "lzfse", value: compression_algorithm(rawValue: 0x801)),
            Algorithm(name: "lzmesh", value: compression_algorithm(rawValue: 0xE05)),
            Algorithm(name: "lzraven", value: compression_algorithm(rawValue: 0xD05)),
        ]
        for algorithm in algorithms {
            let encodeScratchSize = compression_encode_scratch_buffer_size(algorithm.value)
            let decodeScratchSize = compression_decode_scratch_buffer_size(algorithm.value)
            let encodeScratch = UnsafeMutableRawPointer.allocate(
                byteCount: max(1, encodeScratchSize), alignment: 64)
            let decodeScratch = UnsafeMutableRawPointer.allocate(
                byteCount: max(1, decodeScratchSize), alignment: 64)
            defer {
                encodeScratch.deallocate()
                decodeScratch.deallocate()
            }
            let maxRecord = records.map(\.count).max() ?? 0
            let destination = UnsafeMutablePointer<UInt8>.allocate(capacity: maxRecord * 2)
            let decoded = UnsafeMutablePointer<UInt8>.allocate(capacity: maxRecord)
            defer {
                destination.deallocate()
                decoded.deallocate()
            }
            var compressedTotal = 0
            var encodeSeconds = 0.0
            var decodeSeconds = 0.0
            var allMatch = true
            for record in records {
                let startEncode = Date()
                let encoded = record.withUnsafeBytes { raw -> Int in
                    compression_encode_buffer(
                        destination, maxRecord * 2,
                        raw.bindMemory(to: UInt8.self).baseAddress!,
                        record.count, encodeScratch, algorithm.value)
                }
                encodeSeconds += Date().timeIntervalSince(startEncode)
                compressedTotal += encoded
                if encoded <= 0 { allMatch = false; continue }
                let startDecode = Date()
                let decodedCount = compression_decode_buffer(
                    decoded, record.count, destination, encoded,
                    decodeScratch, algorithm.value)
                decodeSeconds += Date().timeIntervalSince(startDecode)
                if decodedCount != record.count {
                    allMatch = false
                    continue
                }
                let match = record.withUnsafeBytes { raw -> Bool in
                    memcmp(raw.baseAddress!, decoded, record.count) == 0
                }
                if !match { allMatch = false }
            }
            print("MISTRAL_LZ alg=\(algorithm.name) records=\(records.count) original=\(original) compressed=\(compressedTotal) ratio=\(Double(compressedTotal) / Double(original)) encode_ms=\(encodeSeconds * 1000) decode_ms=\(decodeSeconds * 1000) bytes_per_decode_ms=\(Double(original) / 1024 / 1024 / (decodeSeconds * 1000)) match=\(allMatch)")
        }
    }

    func testPlanarSplitCompressionWhenAvailable() throws {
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
        let block = try XCTUnwrap(geometry.blocks.first { block in
            if case .moe = block.ffn { return true }
            return false
        })
        let records = try (0..<14).map { expert in
            try reader.readExpertRecord(
                kind: .routed, block: block.block, expert: (expert * 31) % 512)
        }
        let original = records.reduce(0) { $0 + $1.count }
        let alg = compression_algorithm(rawValue: 0xE05)
        let encodeScratch = UnsafeMutableRawPointer.allocate(
            byteCount: max(1, compression_encode_scratch_buffer_size(alg)), alignment: 64)
        let decodeScratch = UnsafeMutableRawPointer.allocate(
            byteCount: max(1, compression_decode_scratch_buffer_size(alg)), alignment: 64)
        defer { encodeScratch.deallocate(); decodeScratch.deallocate() }
        let maxPlane = (records.map(\.count).max() ?? 0) / 17 + 1
        let destination = UnsafeMutablePointer<UInt8>.allocate(capacity: maxPlane * 2)
        let decoded = UnsafeMutablePointer<UInt8>.allocate(capacity: maxPlane)
        defer { destination.deallocate(); decoded.deallocate() }
        var compressedTotal = 0
        var encodeSeconds = 0.0
        var decodeSeconds = 0.0
        var allMatch = true
        for record in records {
            let planeSize = record.count / 17
            var planes: [Data] = []
            planes.reserveCapacity(17)
            for plane in 0..<17 {
                var data = Data(count: planeSize)
                data.withUnsafeMutableBytes { raw in
                    record.withUnsafeBytes { source in
                        let src = source.bindMemory(to: UInt8.self)
                        let dst = raw.bindMemory(to: UInt8.self)
                        for i in 0..<planeSize {
                            dst?[i] = src?[i * 17 + plane] ?? 0
                        }
                    }
                }
                planes.append(data)
            }
            var reconstructed = Data(count: record.count)
            for plane in 0..<17 {
                let data = planes[plane]
                let startEncode = Date()
                let encoded = data.withUnsafeBytes { raw -> Int in
                    compression_encode_buffer(
                        destination, maxPlane * 2,
                        raw.bindMemory(to: UInt8.self).baseAddress!,
                        data.count, encodeScratch, alg)
                }
                encodeSeconds += Date().timeIntervalSince(startEncode)
                compressedTotal += encoded
                if encoded <= 0 { allMatch = false; continue }
                let startDecode = Date()
                let decodedCount = compression_decode_buffer(
                    decoded, data.count, destination, encoded, decodeScratch, alg)
                decodeSeconds += Date().timeIntervalSince(startDecode)
                if decodedCount != data.count { allMatch = false; continue }
                reconstructed.withUnsafeMutableBytes { raw in
                    let dst = raw.bindMemory(to: UInt8.self)
                    for i in 0..<data.count {
                        dst?[i * 17 + plane] = decoded[i]
                    }
                }
            }
            if reconstructed != record { allMatch = false }
        }
        print("MISTRAL_LZ_PLANAR alg=lzmesh records=\(records.count) original=\(original) compressed=\(compressedTotal) ratio=\(Double(compressedTotal) / Double(original)) encode_ms=\(encodeSeconds * 1000) decode_ms=\(decodeSeconds * 1000) match=\(allMatch)")
    }
}
