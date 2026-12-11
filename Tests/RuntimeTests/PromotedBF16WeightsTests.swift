import Foundation
import Metal
import XCTest
import Core
import Package
import MetalBackend
@testable import Runtime

/// Covers the promoted-bf16 dense path introduced for the excluded-dense-weight
/// promotion: a promoted record must never be read through an inline-Q8 reader,
/// and each fused projection must split its promoted rows out and dispatch them
/// through the bf16 kernel while leaving an unpromoted package byte-identical.
final class PromotedBF16WeightsTests: XCTestCase {
    // MARK: - Fail-closed invariant

    func testPromotedRecordIsRejectedByInlineQ8Reader() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let name = "model.language_model.layers.0.linear_attn.in_proj_a.weight"
        let values = DistributedBackendFixture.bf16Matrix(rows: 1, columns: 64, seed: 91)
        try fixture.addRaw(
            named: name, shape: [4, 64],
            data: values.withUnsafeBytes { Data($0) },
            logicalRange: (0, 1), precision: TensorPlacement.bf16Precision
        )
        let backend = try fixture.makeBackend()

        XCTAssertThrowsError(
            try backend.q8WeightBuffer(
                named: name, shape: [4, 64], logicalRange: (0, 1), logicalDimension: 0,
                expectedBytes: 1 * (64 / 64) * 68
            )
        ) { error in
            XCTAssertEqual(error as? DistributedBackendError, .promotedRecordReadAsQ8(name))
        }
    }

    func testUnknownPrecisionMarkerIsRejectedAtLoad() throws {
        let tensor = try TensorID(rawValue: "model.language_model.layers.0.mlp.gate.weight")
        let path = try PackagePath(rawValue: "payloads/dense.bin")
        let range = try ByteRange(offset: 0, length: 16_384)
        XCTAssertThrowsError(
            try TensorPlacement(
                tensor: tensor,
                shape: TensorShape(dimensions: [512, 2560]), logicalRange: nil,
                payloadPath: path, payloadRange: range,
                authoritativeOwner: Rank(rawValue: 0)!, physicalReplicas: [], consumers: [],
                precision: "F16"
            )
        ) { error in
            XCTAssertEqual(error as? PackageError, .invalidStoragePrecision("F16"))
        }
    }

    // MARK: - GDN in_proj_a/b

    func testGDNFusedInProjSplitsPromotedABRows() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.0.linear_attn"
        try fixture.addGDNInProj(prefix: prefix, promoteAB: true)
        let backend = try fixture.makeBackend()

        let weights = try backend.ensureGDNFusedInProjWeight(layer: 0)
        XCTAssertTrue(weights.abIsBF16)
        // q/k/v/z only: qkvCount 192 + z 64 rows at 68 B each.
        XCTAssertEqual(weights.tiles.length, DistributedBackendFixture.aligned16(256 * 68))
        XCTAssertEqual(weights.aBF16?.length, 64 * 2)
        XCTAssertEqual(weights.bBF16?.length, 64 * 2)

        let x = (0..<64).map { Float(($0 % 7) + 1) * 0.03125 }
        let y = try decodeGDNFusedProj(backend: backend, weights: weights, x: x)
        assertGDNFusedProjOutputs(fixture: fixture, y: y, x: x, promoteAB: true)
    }

    func testGDNFusedInProjKeepsSingleQ8DispatchWhenUnpromoted() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.0.linear_attn"
        try fixture.addGDNInProj(prefix: prefix, promoteAB: false)
        let backend = try fixture.makeBackend()

        let weights = try backend.ensureGDNFusedInProjWeight(layer: 0)
        XCTAssertFalse(weights.abIsBF16)
        XCTAssertEqual(weights.tiles.length, DistributedBackendFixture.aligned16(258 * 68))

        let x = (0..<64).map { Float(($0 % 7) + 1) * 0.03125 }
        let y = try decodeGDNFusedProj(backend: backend, weights: weights, x: x)
        assertGDNFusedProjOutputs(fixture: fixture, y: y, x: x, promoteAB: false)
    }

    func testGDNRejectsMixedPrecisionPair() throws {
        let mixed = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.0.linear_attn"
        try mixed.addGDNInProj(prefix: prefix, promoteAB: true, omitB: true)
        let backend = try mixed.makeBackend()
        XCTAssertThrowsError(try backend.ensureGDNFusedInProjWeight(layer: 0)) { error in
            XCTAssertEqual(
                error as? DistributedBackendError,
                .unsupported("mixed precision for linear_attn.in_proj_a/b")
            )
        }
    }

    // MARK: - QSA indexer

    func testQSAFusedInProjSplitsPromotedIndexerRows() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.0.self_attn"
        try fixture.addQSAInProj(prefix: prefix, promoteIndexer: true)
        let backend = try fixture.makeBackend()

        let weights = try backend.ensureQSAFusedInProjWeight(layer: 0)
        XCTAssertTrue(weights.indexIsBF16)
        XCTAssertEqual(weights.tiles.length, DistributedBackendFixture.aligned16(256 * 68))
        XCTAssertEqual(weights.indexQBF16?.length, 64 * 64 * 2)
        XCTAssertEqual(weights.indexKBF16?.length, 64 * 64 * 2)

        let x = (0..<64).map { Float(($0 % 5) + 1) * 0.03125 }
        let y = try decodeQSAFusedProj(backend: backend, weights: weights, x: x)
        assertQSAFusedProjOutputs(fixture: fixture, y: y, x: x, promoteIndexer: true)
    }

    func testQSAFusedInProjKeepsSingleQ8DispatchWhenUnpromoted() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.0.self_attn"
        try fixture.addQSAInProj(prefix: prefix, promoteIndexer: false)
        let backend = try fixture.makeBackend()

        let weights = try backend.ensureQSAFusedInProjWeight(layer: 0)
        XCTAssertFalse(weights.indexIsBF16)
        XCTAssertEqual(weights.tiles.length, DistributedBackendFixture.aligned16(384 * 68))

        let x = (0..<64).map { Float(($0 % 5) + 1) * 0.03125 }
        let y = try decodeQSAFusedProj(backend: backend, weights: weights, x: x)
        assertQSAFusedProjOutputs(fixture: fixture, y: y, x: x, promoteIndexer: false)
    }

    // MARK: - PLE key projection

    func testPLEFusedProjSplitsPromotedKeyRows() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.1.ple"
        try fixture.addPLEProj(prefix: prefix, promoteKey: true)
        let backend = try fixture.makeBackend()

        let weights = try backend.ensurePLEFusedProjWeight()
        XCTAssertTrue(weights.keyIsBF16)
        XCTAssertEqual(weights.tiles.length, DistributedBackendFixture.aligned16(64 * 2720))
        XCTAssertEqual(weights.keyBF16?.length, 256 * 2560 * 2)

        let x = (0..<2560).map { Float(($0 % 9) + 1) * 0.015625 }
        let y = try decodePLEProj(
            backend: backend, weights: weights, x: x,
            wide: 256, dim: 64, embeddingDim: 2560, roundFP16AllRows: true
        )
        assertPLEProjOutputs(fixture: fixture, y: y, x: x, promoteKey: true)
    }

    func testPLEFusedProjKeepsSingleQ8DispatchWhenUnpromoted() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.1.ple"
        try fixture.addPLEProj(prefix: prefix, promoteKey: false)
        let backend = try fixture.makeBackend()

        let weights = try backend.ensurePLEFusedProjWeight()
        XCTAssertFalse(weights.keyIsBF16)
        XCTAssertEqual(weights.tiles.length, DistributedBackendFixture.aligned16(320 * 2720))

        let x = (0..<2560).map { Float(($0 % 9) + 1) * 0.015625 }
        let y = try decodePLEProj(
            backend: backend, weights: weights, x: x,
            wide: 256, dim: 64, embeddingDim: 2560, roundFP16AllRows: true
        )
        assertPLEProjOutputs(fixture: fixture, y: y, x: x, promoteKey: false)
    }

    // MARK: - Dispatch and oracle helpers

    private func decodeGDNFusedProj(
        backend: DistributedBackend, weights: GDNFusedInProjWeight, x: [Float]
    ) throws -> [Float] {
        let xBuffer = try backend.context.makeSharedBuffer(byteCount: x.count * 4)
        x.withUnsafeBytes { xBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let yBuffer = try backend.context.makeSharedBuffer(byteCount: 260 * 4)
        let command = try XCTUnwrap(backend.context.commandQueue.makeCommandBuffer())
        let enc = try XCTUnwrap(command.makeComputeCommandEncoder())
        backend.dispatchGDNFusedInProjGEMV(
            weights: weights, encoder: enc, x: xBuffer, y: yBuffer,
            qkvCount: 192, localV: 64, localVH: 1
        )
        enc.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        return UnsafeBufferPointer(
            start: yBuffer.contents().bindMemory(to: Float.self, capacity: 260), count: 260
        ).map { $0 }
    }

    private func decodeQSAFusedProj(
        backend: DistributedBackend, weights: QSAFusedInProjWeight, x: [Float]
    ) throws -> [Float] {
        let xBuffer = try backend.context.makeSharedBuffer(byteCount: x.count * 4)
        x.withUnsafeBytes { xBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let yBuffer = try backend.context.makeSharedBuffer(byteCount: 384 * 4)
        let command = try XCTUnwrap(backend.context.commandQueue.makeCommandBuffer())
        let enc = try XCTUnwrap(command.makeComputeCommandEncoder())
        backend.dispatchQSAFusedInProjGEMV(
            weights: weights, encoder: enc, x: xBuffer, y: yBuffer,
            localQ: 128, localKV: 64, iqRows: 64, ikRows: 64
        )
        enc.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        return UnsafeBufferPointer(
            start: yBuffer.contents().bindMemory(to: Float.self, capacity: 384), count: 384
        ).map { $0 }
    }

    private func decodePLEProj(
        backend: DistributedBackend, weights: PLEFusedProjWeight, x: [Float],
        wide: Int, dim: Int, embeddingDim: Int, roundFP16AllRows: Bool
    ) throws -> [Float] {
        let xBuffer = try backend.context.makeSharedBuffer(byteCount: x.count * 4)
        x.withUnsafeBytes { xBuffer.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        let yBuffer = try backend.context.makeSharedBuffer(byteCount: (wide + dim) * 4)
        let command = try XCTUnwrap(backend.context.commandQueue.makeCommandBuffer())
        let enc = try XCTUnwrap(command.makeComputeCommandEncoder())
        backend.dispatchPLEKeyValueGEMV(
            weights: weights, encoder: enc, x: xBuffer, y: yBuffer,
            wide: wide, dim: dim, embeddingDim: embeddingDim,
            roundFP16AllRows: roundFP16AllRows, xIsExactFP16: true
        )
        enc.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        return UnsafeBufferPointer(
            start: yBuffer.contents().bindMemory(to: Float.self, capacity: wide + dim), count: wide + dim
        ).map { $0 }
    }

    private func assertGDNFusedProjOutputs(
        fixture: DistributedBackendFixture, y: [Float], x: [Float], promoteAB: Bool,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        let qkv = fixture.gdnQkvTiles()
        // q/k/v (2 x 64 rows) and z (64 rows) keep the inline-Q8 kernel.
        assertQ8Section(
            qkv[0], rows: 64, y: y, offset: 0, x: x, roundOutput: false, file: file, line: line
        )
        assertQ8Section(
            qkv[1], rows: 64, y: y, offset: 64, x: x, roundOutput: false, file: file, line: line
        )
        assertQ8Section(
            qkv[2], rows: 64, y: y, offset: 128, x: x, roundOutput: false, file: file, line: line
        )
        assertQ8Section(
            fixture.gdnZTiles(), rows: 64, y: y, offset: 192, x: x, roundOutput: false,
            file: file, line: line
        )

        if promoteAB {
            assertBF16Section(
                fixture.gdnAValues(), rows: 1, columns: 64, y: y, offset: 256, x: x,
                file: file, line: line
            )
            assertBF16Section(
                fixture.gdnBValues(), rows: 1, columns: 64, y: y, offset: 257, x: x,
                file: file, line: line
            )
        } else {
            assertQ8Section(
                fixture.gdnATiles(), rows: 1, y: y, offset: 256, x: x, roundOutput: false,
                file: file, line: line
            )
            assertQ8Section(
                fixture.gdnBTiles(), rows: 1, y: y, offset: 257, x: x, roundOutput: false,
                file: file, line: line
            )
        }
    }

    private func assertQSAFusedProjOutputs(
        fixture: DistributedBackendFixture, y: [Float], x: [Float], promoteIndexer: Bool,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        assertQ8Section(fixture.qsaQTiles(), rows: 128, y: y, offset: 0, x: x, file: file, line: line)
        assertQ8Section(fixture.qsaKTiles(), rows: 64, y: y, offset: 128, x: x, file: file, line: line)
        assertQ8Section(fixture.qsaVTiles(), rows: 64, y: y, offset: 192, x: x, file: file, line: line)
        if promoteIndexer {
            assertBF16Section(
                fixture.qsaIndexQValues(), rows: 64, columns: 64, y: y, offset: 256, x: x,
                file: file, line: line
            )
            assertBF16Section(
                fixture.qsaIndexKValues(), rows: 64, columns: 64, y: y, offset: 320, x: x,
                file: file, line: line
            )
        } else {
            assertQ8Section(
                fixture.qsaIndexQTiles(), rows: 64, y: y, offset: 256, x: x, roundOutput: false,
                file: file, line: line
            )
            assertQ8Section(
                fixture.qsaIndexKTiles(), rows: 64, y: y, offset: 320, x: x, roundOutput: false,
                file: file, line: line
            )
        }
    }

    private func assertPLEProjOutputs(
        fixture: DistributedBackendFixture, y: [Float], x: [Float], promoteKey: Bool,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        if promoteKey {
            assertBF16Section(
                fixture.pleKeyValues(), rows: 256, columns: 2560, y: y, offset: 0, x: x,
                roundOutput: true, file: file, line: line
            )
            assertQ8Section(
                fixture.pleValueTiles(), rows: 64, y: y, offset: 256, x: x,
                columns: 2560, file: file, line: line
            )
        } else {
            assertQ8Section(
                fixture.pleKeyTiles(), rows: 256, y: y, offset: 0, x: x,
                columns: 2560, file: file, line: line
            )
            assertQ8Section(
                fixture.pleValueTiles(), rows: 64, y: y, offset: 256, x: x,
                columns: 2560, file: file, line: line
            )
        }
    }

    private func assertQ8Section(
        _ tiles: [UInt8], rows: Int, y: [Float], offset yOffset: Int,
        x: [Float], columns: Int = 64, roundOutput: Bool = true,
        file: StaticString, line: UInt
    ) {
        let expected = DistributedBackendFixture.q8Project(
            tiles, rows: rows, columns: columns, input: x, roundOutput: roundOutput
        )
        for row in 0..<rows {
            XCTAssertEqual(
                y[yOffset + row], expected[row], accuracy: max(1e-6, abs(expected[row]) * 1e-5),
                "row \(row)", file: file, line: line
            )
        }
    }

    private func assertBF16Section(
        _ values: [UInt16], rows: Int, columns: Int, y: [Float], offset yOffset: Int,
        x: [Float], roundOutput: Bool = false, file: StaticString, line: UInt
    ) {
        let raw = DistributedBackendFixture.bf16Project(
            values, rows: rows, columns: columns, input: x
        )
        let expected = roundOutput ? raw.map { Float(Float16($0)) } : raw
        for row in 0..<rows {
            XCTAssertEqual(
                y[yOffset + row], expected[row], accuracy: max(1e-5, abs(expected[row]) * 1e-5),
                "row \(row)", file: file, line: line
            )
        }
    }
}

// MARK: - Fixture extensions for the promoted dense projections

extension DistributedBackendFixture {
    static func aligned16(_ byteCount: Int) -> Int { max(16, (byteCount + 15) & ~15) }

    static func bf16Matrix(rows: Int, columns: Int, seed: UInt64) -> [UInt16] {
        var rng = DistributedBackendRNG(seed: seed)
        return (0..<(rows * columns)).map { _ in
            // Positive, order-1 magnitudes keep the dot-product oracle stable.
            BF16.fromFloat(0.002 + Float(rng.next() % 37) * 0.0005)
        }
    }

    static func bf16Project(_ values: [UInt16], rows: Int, columns: Int, input: [Float]) -> [Float] {
        (0..<rows).map { row in
            var total = Float(0)
            for column in 0..<columns {
                total += BF16.toFloat(values[row * columns + column]) * input[column]
            }
            return total
        }
    }

    func addGDNInProj(prefix: String, promoteAB: Bool, omitB: Bool = false) throws {
        let q = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 41)
        let k = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 42)
        let v = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 43)
        for (offset, tiles) in [(UInt64(0), q), (256, k), (512, v)] {
            try addRaw(
                named: prefix + ".in_proj_qkv.weight", shape: [768, 64], data: Data(tiles),
                logicalRange: (offset, 64)
            )
        }
        try addRaw(
            named: prefix + ".in_proj_z.weight", shape: [256, 64],
            data: Data(DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 44)),
            logicalRange: (0, 64)
        )
        if promoteAB {
            try addRaw(
                named: prefix + ".in_proj_a.weight", shape: [4, 64],
                data: DistributedBackendFixture.bf16Matrix(rows: 1, columns: 64, seed: 45)
                    .withUnsafeBytes { Data($0) },
                logicalRange: (0, 1), precision: TensorPlacement.bf16Precision
            )
            if !omitB {
                try addRaw(
                    named: prefix + ".in_proj_b.weight", shape: [4, 64],
                    data: DistributedBackendFixture.bf16Matrix(rows: 1, columns: 64, seed: 46)
                        .withUnsafeBytes { Data($0) },
                    logicalRange: (0, 1), precision: TensorPlacement.bf16Precision
                )
            }
        } else {
            try addRaw(
                named: prefix + ".in_proj_a.weight", shape: [4, 64],
                data: Data(DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 45)),
                logicalRange: (0, 1)
            )
            if !omitB {
                try addRaw(
                    named: prefix + ".in_proj_b.weight", shape: [4, 64],
                    data: Data(DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 46)),
                    logicalRange: (0, 1)
                )
            }
        }
    }

    func addQSAInProj(prefix: String, promoteIndexer: Bool) throws {
        try addRaw(
            named: prefix + ".q_proj.weight", shape: [512, 64],
            data: Data(DistributedBackendFixture.q8(rows: 128, columns: 64, seed: 51)),
            logicalRange: (0, 128)
        )
        try addRaw(
            named: prefix + ".k_proj.weight", shape: [128, 64],
            data: Data(DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 52)),
            logicalRange: (0, 64)
        )
        try addRaw(
            named: prefix + ".v_proj.weight", shape: [128, 64],
            data: Data(DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 53)),
            logicalRange: (0, 64)
        )
        if promoteIndexer {
            try addRaw(
                named: prefix + ".indexer.index_q_proj.weight", shape: [64, 64],
                data: DistributedBackendFixture.bf16Matrix(rows: 64, columns: 64, seed: 54)
                    .withUnsafeBytes { Data($0) },
                precision: TensorPlacement.bf16Precision
            )
            try addRaw(
                named: prefix + ".indexer.index_k_proj.weight", shape: [64, 64],
                data: DistributedBackendFixture.bf16Matrix(rows: 64, columns: 64, seed: 55)
                    .withUnsafeBytes { Data($0) },
                precision: TensorPlacement.bf16Precision
            )
        } else {
            try addRaw(
                named: prefix + ".indexer.index_q_proj.weight", shape: [64, 64],
                data: Data(DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 54))
            )
            try addRaw(
                named: prefix + ".indexer.index_k_proj.weight", shape: [64, 64],
                data: Data(DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 55))
            )
        }
    }

    func addPLEProj(prefix: String, promoteKey: Bool) throws {
        let embeddingDim = 2560
        if promoteKey {
            try addRaw(
                named: prefix + ".key_proj.weight", shape: [256, UInt64(embeddingDim)],
                data: DistributedBackendFixture.bf16Matrix(rows: 256, columns: embeddingDim, seed: 61)
                    .withUnsafeBytes { Data($0) },
                precision: TensorPlacement.bf16Precision
            )
        } else {
            try addRaw(
                named: prefix + ".key_proj.weight", shape: [256, UInt64(embeddingDim)],
                data: Data(DistributedBackendFixture.q8(rows: 256, columns: embeddingDim, seed: 61))
            )
        }
        try addRaw(
            named: prefix + ".value_proj.weight", shape: [64, UInt64(embeddingDim)],
            data: Data(DistributedBackendFixture.q8(rows: 64, columns: embeddingDim, seed: 62))
        )
    }

    // MARK: Stored tiles for the oracles

    func gdnQkvTiles() -> [[UInt8]] { [
        DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 41),
        DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 42),
        DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 43),
    ] }
    func gdnZTiles() -> [UInt8] { DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 44) }
    func gdnATiles() -> [UInt8] { DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 45) }
    func gdnBTiles() -> [UInt8] { DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 46) }
    func gdnAValues() -> [UInt16] {
        DistributedBackendFixture.bf16Matrix(rows: 1, columns: 64, seed: 45)
    }
    func gdnBValues() -> [UInt16] {
        DistributedBackendFixture.bf16Matrix(rows: 1, columns: 64, seed: 46)
    }

    func qsaQTiles() -> [UInt8] { DistributedBackendFixture.q8(rows: 128, columns: 64, seed: 51) }
    func qsaKTiles() -> [UInt8] { DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 52) }
    func qsaVTiles() -> [UInt8] { DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 53) }
    func qsaIndexQTiles() -> [UInt8] { DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 54) }
    func qsaIndexKTiles() -> [UInt8] { DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 55) }
    func qsaIndexQValues() -> [UInt16] {
        DistributedBackendFixture.bf16Matrix(rows: 64, columns: 64, seed: 54)
    }
    func qsaIndexKValues() -> [UInt16] {
        DistributedBackendFixture.bf16Matrix(rows: 64, columns: 64, seed: 55)
    }

    func pleKeyTiles() -> [UInt8] {
        DistributedBackendFixture.q8(rows: 256, columns: 2560, seed: 61)
    }
    func pleValueTiles() -> [UInt8] {
        DistributedBackendFixture.q8(rows: 64, columns: 2560, seed: 62)
    }
    func pleKeyValues() -> [UInt16] {
        DistributedBackendFixture.bf16Matrix(rows: 256, columns: 2560, seed: 61)
    }
}
