import Foundation
import XCTest
import Package
import MetalBackend
@testable import Runtime
@testable import Packer

final class DenseShardTests: XCTestCase {
    func testDeliveredHyperConnectionNamesAreReplicated() throws {
        let sourceRoot = temporaryURL()
        let names = ["attn_hyper_connection", "mlp_hyper_connection"].flatMap { prefix in
            ["block_inject_weight", "input_mix_weight_down", "input_mix_weight_up"].map {
                "model.language_model.layers.0.\(prefix).\($0).weight"
            }
        }
        let extra = names.enumerated().map { q8($1, 4, 2_560, UInt8($0 + 80)) }
        _ = try SSDAITestFixture.packFixture(root: sourceRoot, extraResident: extra)
        let output = temporaryURL()
        defer {
            try? FileManager.default.removeItem(at: sourceRoot)
            try? FileManager.default.removeItem(at: output)
        }

        let packages = try V3Packer.pack(sourceDirectory: sourceRoot, outputRootDirectory: output)
        for name in names {
            let placements = packages.flatMap { $0.manifest.placements.filter { $0.tensor.rawValue == name } }
            XCTAssertEqual(placements.count, 4, name)
            XCTAssertTrue(placements.allSatisfy { $0.logicalRange == nil && $0.authoritativeOwner.rawValue == 0 }, name)
            XCTAssertTrue(placements.allSatisfy { $0.physicalReplicas.map(\.rawValue) == [1, 2, 3] }, name)
        }
    }

    func testQSAKVPlacementsRestrictConsumersToPhysicalPair() throws {
        let sourceRoot = temporaryURL()
        let extra = [q8("model.language_model.layers.0.self_attn.k_proj.weight", 512, 2_560, 90)]
        _ = try SSDAITestFixture.packFixture(root: sourceRoot, extraResident: extra)
        let output = temporaryURL()
        defer {
            try? FileManager.default.removeItem(at: sourceRoot)
            try? FileManager.default.removeItem(at: output)
        }

        let packages = try V3Packer.pack(sourceDirectory: sourceRoot, outputRootDirectory: output)
        let placements = packages.flatMap { $0.manifest.placements.filter { $0.tensor.rawValue == extra[0].name } }
        for placement in placements {
            let expected: [UInt8] = placement.authoritativeOwner.rawValue == 0 ? [0, 1] : [2, 3]
            XCTAssertEqual(placement.consumers.map(\.rawValue), expected)
        }
    }

    func testQSAQueryProjectionPacksSixCompleteInterleavedHeadsPerRank() throws {
        let sourceRoot = temporaryURL()
        let tensor = markedQSAQueryProjection()
        _ = try SSDAITestFixture.packFixture(root: sourceRoot, extraResident: [tensor])
        let output = temporaryURL()
        defer {
            try? FileManager.default.removeItem(at: sourceRoot)
            try? FileManager.default.removeItem(at: output)
        }

        let packages = try V3Packer.pack(sourceDirectory: sourceRoot, outputRootDirectory: output)
        let groups = 2_560 / 64
        for rank in 0..<4 {
            let placements = try authoritative(tensor.name, packages: packages)
                .filter { $0.1.authoritativeOwner.rawValue == UInt8(rank) }
                .sorted { try XCTUnwrap($0.1.logicalRange).offset < XCTUnwrap($1.1.logicalRange).offset }
            let expectedStart = UInt64(rank * 6 * 2 * 256)
            let ranges = try placements.map { try XCTUnwrap($0.1.logicalRange) }
            XCTAssertEqual(ranges.first?.offset, expectedStart)
            XCTAssertEqual(ranges.map(\.length).reduce(0, +), 6 * 2 * 256)
            var next = expectedStart
            for (package, placement) in placements {
                let range = try XCTUnwrap(placement.logicalRange)
                XCTAssertEqual(range.offset, next)
                next += range.length
                let data = try read(placement, package: package).prefix(Int(range.length) * groups * TilePacker.q8TileBytes)
                for localRow in 0..<Int(range.length) {
                    let sourceRow = Int(range.offset) + localRow
                    let marker = [UInt8(sourceRow & 0xFF), UInt8(sourceRow >> 8)]
                    for group in 0..<groups {
                        let tile = (localRow * groups + group) * TilePacker.q8TileBytes
                        XCTAssertEqual(Array(data[tile..<(tile + 64)]), Array(repeating: marker, count: 32).flatMap { $0 })
                        XCTAssertEqual(Array(data[(tile + 64)..<(tile + 68)]), marker + marker)
                    }
                }
            }
            XCTAssertEqual(next, expectedStart + 6 * 2 * 256)
        }
        try assertQ8RoundTrip(tensor, placements: authoritative(tensor.name, packages: packages))
    }

    func testRealShapeGDNAndQSAPlacementsReconstructEveryByte() throws {
        let sourceRoot = temporaryURL()
        let extra = [
            q8("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 10_240, 2_560, 31),
            q8("model.language_model.layers.0.linear_attn.in_proj_z.weight", 6_144, 2_560, 32),
            q8("model.language_model.layers.0.linear_attn.in_proj_a.weight", 48, 2_560, 33),
            q8("model.language_model.layers.0.linear_attn.in_proj_b.weight", 48, 2_560, 34),
            q8("model.language_model.layers.0.linear_attn.out_proj.weight", 2_560, 6_144, 35),
            .bf16(name: "model.language_model.layers.0.linear_attn.conv1d.weight", shape: [10_240, 1, 4], seed: 36),
            .bf16(name: "model.language_model.layers.0.linear_attn.A_log", shape: [48], seed: 37),
            .bf16(name: "model.language_model.layers.0.linear_attn.dt_bias", shape: [48], seed: 38),
            q8("model.language_model.layers.0.self_attn.q_proj.weight", 12_288, 2_560, 39),
            q8("model.language_model.layers.0.self_attn.k_proj.weight", 512, 2_560, 40),
            q8("model.language_model.layers.0.self_attn.v_proj.weight", 512, 2_560, 41),
            q8("model.language_model.layers.0.self_attn.o_proj.weight", 2_560, 6_144, 42)
        ]
        _ = try SSDAITestFixture.packFixture(root: sourceRoot, extraResident: extra)
        let output = temporaryURL()
        defer {
            try? FileManager.default.removeItem(at: sourceRoot)
            try? FileManager.default.removeItem(at: output)
        }

        let packages = try V3Packer.pack(sourceDirectory: sourceRoot, outputRootDirectory: output)
        try NodePackageManifest.validateCluster(packages.map(\.manifest))
        for tensor in extra {
            let placements = authoritative(tensor.name, packages: packages)
            let expectedPlacementCount: Int
            if tensor.name.contains("in_proj_qkv") || tensor.name.contains("conv1d") {
                expectedPlacementCount = 12
            } else if tensor.name.contains(".k_proj") || tensor.name.contains(".v_proj") {
                expectedPlacementCount = 2
            } else if tensor.name.contains(".q_proj") {
                expectedPlacementCount = 4
            } else {
                expectedPlacementCount = 4
            }
            XCTAssertEqual(try logicalRanges(placements).count, expectedPlacementCount, tensor.name)
            let expectedDimension = tensor.name.contains(".out_proj.weight") || tensor.name.contains(".o_proj.weight") ? 1 : 0
            XCTAssertTrue(placements.allSatisfy { $0.1.logicalDimension == expectedDimension }, tensor.name)
            if tensor.dtype == 0 {
                try assertQ8RoundTrip(tensor, placements: placements)
            } else {
                try assertRawRoundTrip(tensor, placements: placements)
            }
        }
        let kv = try logicalRanges(authoritative("model.language_model.layers.0.self_attn.k_proj.weight", packages: packages))
        XCTAssertEqual(kv[0].placement.physicalReplicas.map(\.rawValue), [1])
        XCTAssertEqual(kv[1].placement.physicalReplicas.map(\.rawValue), [3])
    }

    func testDistributedBackendLoadsCompleteOrderedRealPackerQ8RowSequence() throws {
        let sourceRoot = temporaryURL()
        let generated = q8("model.language_model.layers.0.self_attn.q_proj.weight", 12_288, 2_560, 73)
        var scales = Data(count: generated.scales.count)
        let scale = BF16.fromFloat(1.0 / 1_024).littleEndian
        for offset in stride(from: 0, to: scales.count, by: 2) {
            withUnsafeBytes(of: scale) { scales.replaceSubrange(offset..<(offset + 2), with: $0) }
        }
        let tensor = SSDAITestTensor(
            name: generated.name, dtype: generated.dtype, shape: generated.shape, bits: generated.bits,
            payload: generated.payload, scales: scales, biases: Data(count: generated.biases.count)
        )
        _ = try SSDAITestFixture.packFixture(root: sourceRoot, extraResident: [tensor])
        let output = temporaryURL()
        defer {
            try? FileManager.default.removeItem(at: sourceRoot)
            try? FileManager.default.removeItem(at: output)
        }
        let packages = try V3Packer.pack(sourceDirectory: sourceRoot, outputRootDirectory: output)
        let package = packages[0]
        let placements = package.manifest.placements.filter {
            $0.tensor.rawValue == tensor.name && $0.logicalRange != nil
        }
        XCTAssertEqual(placements.count, 192)
        XCTAssertTrue(placements.allSatisfy { $0.logicalRange?.length == 16 })

        let configuration = DistributedBackendConfiguration(
            hiddenDim: 2_560, hcStreams: 4, hcLowRank: 320,
            gdnLocalKeyHeads: 4, gdnLocalValueHeads: 12, gdnKeyDim: 128, gdnValueDim: 128,
            qsaLocalQHeads: 6, qsaLocalKVHeads: 1, qsaHeadDim: 256, qsaRotaryDim: 64,
            indexerHeads: 4, indexerHeadDim: 128, indexerBudget: 2_048, indexerCompressRatio: 4,
            maxSeqLen: 16, pleHeads: 16, pleHeadDim: 160,
            pleConstants: DistributedPLEConstants(
                eosTokenID: 0, ngramSize: 3, offsets: (0..<16).map(UInt64.init),
                vocabularySizes: [UInt64](repeating: 1, count: 16), layerMultipliers: [1, 2, 3]
            )
        )
        let context = try MetalContext()
        let backend = try DistributedBackend(
            context: context,
            state: SessionState(context: context, config: SessionState.Config(maxSeqLen: 16)),
            manifest: package.manifest, packageRoot: package.root,
            resolvedPayloads: package.resolvedPayloads,
            configuration: configuration, cacheCapacity: 1
        )
        let input = (0..<2_560).map { Float($0 % 17) * 0.002 - 0.016 }

        let actual = try backend.q8Project(
            name: tensor.name, rows: 12_288, columns: 2_560, input: input,
            logicalRange: (0, 3_072), logicalDimension: 0
        )

        let expectedTiles = try TilePacker.packQ8Inline(
            packedWeights: tensor.payload.prefix(3_072 * 2_560),
            scalesBF16: tensor.scales.prefix(3_072 * 40 * 2),
            biasesBF16: tensor.biases.prefix(3_072 * 40 * 2),
            rows: 3_072, cols: 2_560
        )
        let expected = Self.projectQ8(expectedTiles, rows: 3_072, columns: 2_560, input: input)
        XCTAssertEqual(actual, expected)
    }

    private static func projectQ8(_ tiles: Data, rows: Int, columns: Int, input: [Float]) -> [Float] {
        let bytes = [UInt8](tiles)
        return (0..<rows).map { row in
            var total: Float = 0
            for group in 0..<(columns / 64) {
                let base = (row * (columns / 64) + group) * TilePacker.q8TileBytes
                let scale = BF16.toFloat(UInt16(bytes[base + 64]) | UInt16(bytes[base + 65]) << 8)
                let bias = BF16.toFloat(UInt16(bytes[base + 66]) | UInt16(bytes[base + 67]) << 8)
                for lane in 0..<64 {
                    total += (Float(bytes[base + lane]) * scale + bias) * Float(Float16(input[group * 64 + lane]))
                }
            }
            return Float(Float16(total))
        }
    }

    private func assertQ8RoundTrip(
        _ source: SSDAITestTensor,
        placements: [(VerifiedNodePackage, TensorPlacement)]
    ) throws {
        let rows = Int(source.shape[0])
        let columns = Int(source.shape[1])
        let columnShard = source.name.contains(".out_proj.weight") || source.name.contains(".o_proj.weight")
        var weights = Data(count: source.payload.count)
        var scales = Data(count: source.scales.count)
        var biases = Data(count: source.biases.count)
        for (package, placement) in placements {
            let range = try XCTUnwrap(placement.logicalRange)
            let shardRows = columnShard ? rows : Int(range.length)
            let shardColumns = columnShard ? Int(range.length) : columns
            let rawCount = shardRows * shardColumns / 64 * TilePacker.q8TileBytes
            let data = try read(placement, package: package).prefix(rawCount)
            let unpacked = unpack(data, rows: shardRows, columns: shardColumns)
            if columnShard {
                for row in 0..<rows {
                    copy(
                        unpacked.weights, to: &weights,
                        sourceOffset: row * shardColumns,
                        destinationOffset: row * columns + Int(range.offset), count: shardColumns
                    )
                    let sourceScale = row * (shardColumns / 64) * 2
                    let destinationScale = (row * (columns / 64) + Int(range.offset) / 64) * 2
                    let byteCount = shardColumns / 64 * 2
                    copy(unpacked.scales, to: &scales, sourceOffset: sourceScale, destinationOffset: destinationScale, count: byteCount)
                    copy(unpacked.biases, to: &biases, sourceOffset: sourceScale, destinationOffset: destinationScale, count: byteCount)
                }
            } else {
                copy(
                    unpacked.weights, to: &weights, sourceOffset: 0, destinationOffset: Int(range.offset) * columns,
                    count: unpacked.weights.count)
                let destination = Int(range.offset) * (columns / 64) * 2
                copy(unpacked.scales, to: &scales, sourceOffset: 0, destinationOffset: destination, count: unpacked.scales.count)
                copy(unpacked.biases, to: &biases, sourceOffset: 0, destinationOffset: destination, count: unpacked.biases.count)
            }
        }
        XCTAssertEqual(weights, source.payload, source.name)
        XCTAssertEqual(scales, source.scales, source.name)
        XCTAssertEqual(biases, source.biases, source.name)
    }

    private func assertRawRoundTrip(
        _ source: SSDAITestTensor,
        placements: [(VerifiedNodePackage, TensorPlacement)]
    ) throws {
        var result = Data(count: source.payload.count)
        let rowBytes = source.shape.prefix { $0 > 0 }.dropFirst().map(Int.init).reduce(1, *) * 2
        for (package, placement) in placements {
            let range = try XCTUnwrap(placement.logicalRange)
            let count = Int(range.length) * rowBytes
            let part = try read(placement, package: package).prefix(count)
            result.replaceSubrange((Int(range.offset) * rowBytes)..<(Int(range.offset) * rowBytes + count), with: part)
        }
        XCTAssertEqual(result, source.payload, source.name)
    }

    private func unpack(_ data: Data, rows: Int, columns: Int) -> (weights: Data, scales: Data, biases: Data) {
        var weights = Data()
        var scales = Data()
        var biases = Data()
        for index in 0..<(rows * columns / 64) {
            let offset = index * TilePacker.q8TileBytes
            weights.append(data[offset..<(offset + 64)])
            scales.append(data[(offset + 64)..<(offset + 66)])
            biases.append(data[(offset + 66)..<(offset + 68)])
        }
        return (weights, scales, biases)
    }

    private func copy(
        _ source: Data,
        to destination: inout Data,
        sourceOffset: Int,
        destinationOffset: Int,
        count: Int
    ) {
        destination.replaceSubrange(
            destinationOffset..<(destinationOffset + count),
            with: source[sourceOffset..<(sourceOffset + count)]
        )
    }

    private func logicalRanges(
        _ placements: [(VerifiedNodePackage, TensorPlacement)]
    ) throws -> [(range: (offset: UInt64, end: UInt64), placement: TensorPlacement)] {
        let sorted = try placements.sorted { try XCTUnwrap($0.1.logicalRange).offset < XCTUnwrap($1.1.logicalRange).offset }
        var result: [(range: (offset: UInt64, end: UInt64), placement: TensorPlacement)] = []
        for (_, placement) in sorted {
            let range = try XCTUnwrap(placement.logicalRange)
            if var previous = result.last,
                previous.range.end == range.offset,
                previous.placement.authoritativeOwner == placement.authoritativeOwner,
                previous.placement.physicalReplicas == placement.physicalReplicas
            {
                previous.range = (previous.range.offset, range.end)
                result[result.count - 1] = previous
            } else {
                result.append(((range.offset, range.end), placement))
            }
        }
        return result
    }

    private func authoritative(
        _ tensor: String,
        packages: [VerifiedNodePackage]
    ) -> [(VerifiedNodePackage, TensorPlacement)] {
        packages.flatMap { package in
            package.manifest.placements.filter {
                $0.tensor.rawValue == tensor && $0.authoritativeOwner == package.manifest.rank
            }.map { (package, $0) }
        }
    }

    private func read(_ placement: TensorPlacement, package: VerifiedNodePackage) throws -> Data {
        let url = try XCTUnwrap(package.resolvedPayloads[placement.payloadPath])
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        try handle.seek(toOffset: placement.payloadRange.offset)
        return try XCTUnwrap(try handle.read(upToCount: Int(placement.payloadRange.length)))
    }

    private func markedQSAQueryProjection() -> SSDAITestTensor {
        let rows = 12_288
        let columns = 2_560
        let groups = columns / 64
        var weights = Data(count: rows * columns)
        var scales = Data(count: rows * groups * 2)
        var biases = Data(count: rows * groups * 2)
        for row in 0..<rows {
            let marker = [UInt8(row & 0xFF), UInt8(row >> 8)]
            weights.withUnsafeMutableBytes { raw in
                let bytes = raw.bindMemory(to: UInt8.self)
                for column in stride(from: 0, to: columns, by: 2) {
                    bytes[row * columns + column] = marker[0]
                    bytes[row * columns + column + 1] = marker[1]
                }
            }
            func markCompanion(_ data: inout Data) {
                data.withUnsafeMutableBytes { raw in
                    let bytes = raw.bindMemory(to: UInt8.self)
                    for group in 0..<groups {
                        bytes[(row * groups + group) * 2] = marker[0]
                        bytes[(row * groups + group) * 2 + 1] = marker[1]
                    }
                }
            }
            markCompanion(&scales)
            markCompanion(&biases)
        }
        return SSDAITestTensor(
            name: "model.language_model.layers.0.self_attn.q_proj.weight",
            dtype: 0,
            shape: [UInt32(rows), UInt32(columns), 0, 0],
            bits: 8,
            payload: weights,
            scales: scales,
            biases: biases
        )
    }

    private func q8(_ name: String, _ rows: Int, _ columns: Int, _ seed: UInt8) -> SSDAITestTensor {
        .quantized(name: name, rows: rows, columns: columns, bits: 8, seed: seed)
    }

    private func temporaryURL() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-dense-\(UUID().uuidString)", isDirectory: true)
    }
}
