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
        let fixture = try DistributedBackendFixture(configuration: .parity)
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
                authoritativeOwner: Rank.zero, physicalReplicas: [], consumers: [],
                precision: "F16"
            )
        ) { error in
            XCTAssertEqual(error as? PackageError, .invalidStoragePrecision("F16"))
        }
    }

    // MARK: - GDN in_proj_a/b

    func testGDNFusedInProjSplitsPromotedABRows() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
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
        let fixture = try DistributedBackendFixture(configuration: .parity)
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
        let mixed = try DistributedBackendFixture(configuration: .parity)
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
        let fixture = try DistributedBackendFixture(configuration: .parity)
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
        let fixture = try DistributedBackendFixture(configuration: .parity)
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
        let fixture = try DistributedBackendFixture(configuration: .parity)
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
        let fixture = try DistributedBackendFixture(configuration: .parity)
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

    // MARK: - BF16 SmallM, 4-row GEMV, and Short-Context QSA index_q Omission

    func testBF16SmallMGEMVIsBitIdenticalToFourRowBF16GEMV() throws {
        let context = try MetalContext()
        let rows = 4
        let cols = 10_240
        let weights = DistributedBackendFixture.bf16Matrix(rows: rows, columns: cols, seed: 701)
        let x = (0..<cols).map { Float((($0 * 7) % 13) - 6) * 0.0078125 }
        let wBuf = try context.makeSharedBuffer(byteCount: weights.count * 2)
        try weights.withUnsafeBytes { try wBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        let xBuf = try context.makeSharedBuffer(byteCount: x.count * 4)
        try x.withUnsafeBytes { try xBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        let ySmall = try context.makeSharedBuffer(byteCount: rows * 4)
        let yFour = try context.makeSharedBuffer(byteCount: rows * 4)
        let cmd = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        try MetalOps.encodeBF16GEMV(
            context: context, commandBuffer: cmd,
            weights: wBuf, x: xBuf, y: ySmall, rows: rows, cols: cols
        )
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        var mU = UInt32(rows), kU = UInt32(cols), rU = UInt32(0)
        enc.setComputePipelineState(context.gemvBF16PSO)
        enc.setBuffer(wBuf, offset: 0, index: 0)
        enc.setBuffer(xBuf, offset: 0, index: 1)
        enc.setBuffer(yFour, offset: 0, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&rU, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        let actualSmall = UnsafeBufferPointer(
            start: ySmall.contents().bindMemory(to: Float.self, capacity: rows), count: rows
        ).map { $0 }
        let actualFour = UnsafeBufferPointer(
            start: yFour.contents().bindMemory(to: Float.self, capacity: rows), count: rows
        ).map { $0 }
        XCTAssertEqual(actualSmall, actualFour, "gemv_bf16_smallm must be 0-ULP bit-identical to gemv_bf16")
        assertBF16Section(weights, rows: rows, columns: cols, y: actualSmall, offset: 0, x: x, file: #filePath, line: #line)
    }

    func testBF16FourRowGEMVMatchesOracleForRouterAndNonMultipleShapes() throws {
        let context = try MetalContext()
        for (rows, cols, roundRows) in [(512, 2560, 0), (17, 2560, 9), (19, 130, 5)] {
            let weights = DistributedBackendFixture.bf16Matrix(rows: rows, columns: cols, seed: UInt64(rows * 31 + cols))
            let x = (0..<cols).map { Float((($0 * 5) % 11) - 5) * 0.015625 }
            let wBuf = try context.makeSharedBuffer(byteCount: weights.count * 2)
            try weights.withUnsafeBytes { try wBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
            let xBuf = try context.makeSharedBuffer(byteCount: x.count * 4)
            try x.withUnsafeBytes { try xBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
            let yBuf = try context.makeSharedBuffer(byteCount: rows * 4)
            let cmd = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
            try MetalOps.encodeBF16GEMV(
                context: context, commandBuffer: cmd,
                weights: wBuf, x: xBuf, y: yBuf, rows: rows, cols: cols,
                roundFP16Rows: roundRows
            )
            cmd.commit()
            cmd.waitUntilCompleted()
            let actual = UnsafeBufferPointer(
                start: yBuf.contents().bindMemory(to: Float.self, capacity: rows), count: rows
            ).map { $0 }
            let raw = DistributedBackendFixture.bf16Project(weights, rows: rows, columns: cols, input: x)
            for r in 0..<rows {
                let expected = r < roundRows ? Float(Float16(raw[r])) : raw[r]
                XCTAssertEqual(actual[r], expected, accuracy: max(1e-4, abs(expected) * 1e-4), "shape \(rows)x\(cols) row \(r)")
            }
        }
    }

    func testQSAFusedInProjOmitsIndexQWhenRequestedWhileKeepingIndexKExact() throws {
        for promoteIndexer in [true, false] {
            let fixture = try DistributedBackendFixture(configuration: .parity)
            let prefix = "model.language_model.layers.0.self_attn"
            try fixture.addQSAInProj(prefix: prefix, promoteIndexer: promoteIndexer)
            let backend = try fixture.makeBackend()
            let weights = try backend.ensureQSAFusedInProjWeight(layer: 0)
            let x = (0..<64).map { Float(($0 % 5) + 1) * 0.03125 }
            let xBuffer = try backend.context.makeSharedBuffer(byteCount: x.count * 4)
            try x.withUnsafeBytes { try xBuffer.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
            let yBuffer = try backend.context.makeSharedBuffer(byteCount: 384 * 4)
            let sentinel = Float(-777.25)
            let yPtr = yBuffer.contents().bindMemory(to: Float.self, capacity: 384)
            for i in 0..<384 { yPtr[i] = sentinel }
            let command = try XCTUnwrap(backend.context.commandQueue.makeCommandBuffer())
            let enc = try XCTUnwrap(command.makeComputeCommandEncoder())
            backend.dispatchQSAFusedInProjGEMV(
                weights: weights, encoder: enc, x: xBuffer, y: yBuffer,
                localQ: 128, localKV: 64, iqRows: 64, ikRows: 64,
                includeIndexQ: false
            )
            enc.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            let y = Array(UnsafeBufferPointer(start: yPtr, count: 384))
            assertQ8Section(fixture.qsaQTiles(), rows: 128, y: y, offset: 0, x: x, file: #filePath, line: #line)
            assertQ8Section(fixture.qsaKTiles(), rows: 64, y: y, offset: 128, x: x, file: #filePath, line: #line)
            assertQ8Section(fixture.qsaVTiles(), rows: 64, y: y, offset: 192, x: x, file: #filePath, line: #line)
            // index_q slot [256..<320] must stay untouched!
            for row in 256..<320 {
                XCTAssertEqual(y[row], sentinel, "index_q row \(row) should not be written when includeIndexQ == false")
            }
            if promoteIndexer {
                assertBF16Section(
                    fixture.qsaIndexKValues(), rows: 64, columns: 64, y: y, offset: 320, x: x,
                    file: #filePath, line: #line
                )
            } else {
                assertQ8Section(
                    fixture.qsaIndexKTiles(), rows: 64, y: y, offset: 320, x: x, roundOutput: false,
                    file: #filePath, line: #line
                )
            }
        }
    }

    func testQSA8WaySparseAttentionIsBitIdenticalTo4WayForDenseAndSparseKeepMasks() throws {
        let context = try MetalContext()
        let Hq = 8
        let Hkv = 2
        let headDim = 256
        let visible = 139
        let groups = 4

        let qGate = (0..<(Hq * 2 * headDim)).map { i -> Float in
            Float(Float16(Float(((i * 17 + 5) % 29) - 14) * 0.0625))
        }
        let kvEntries = visible * Hkv
        let kCache = (0..<(kvEntries * headDim)).map { UInt8(($0 * 13 + 7) & 0xFF) }
        let vCache = (0..<(kvEntries * headDim)).map { UInt8(($0 * 19 + 3) & 0xFF) }
        let kScales = (0..<(kvEntries * groups)).map { Float16(0.0078125 + Float($0 % 5) * 0.001953125) }
        let kBiases = (0..<(kvEntries * groups)).map { Float16(-0.5 + Float($0 % 7) * 0.125) }
        let vScales = (0..<(kvEntries * groups)).map { Float16(0.00390625 + Float($0 % 4) * 0.001953125) }
        let vBiases = (0..<(kvEntries * groups)).map { Float16(-0.25 + Float($0 % 6) * 0.0625) }
        let denseKeep = [UInt8](repeating: 1, count: visible)
        let sparseKeep = (0..<visible).map { UInt8((($0 * 7 + 3) % 5 != 0) ? 1 : 0) }

        let qBuf = try context.makeSharedBuffer(byteCount: qGate.count * 4)
        try qGate.withUnsafeBytes { try qBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        let kBuf = try context.makeSharedBuffer(byteCount: kCache.count)
        try kCache.withUnsafeBytes { try kBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        let vBuf = try context.makeSharedBuffer(byteCount: vCache.count)
        try vCache.withUnsafeBytes { try vBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        let ksBuf = try context.makeSharedBuffer(byteCount: kScales.count * 2)
        try kScales.withUnsafeBytes { try ksBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        let kbBuf = try context.makeSharedBuffer(byteCount: kBiases.count * 2)
        try kBiases.withUnsafeBytes { try kbBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        let vsBuf = try context.makeSharedBuffer(byteCount: vScales.count * 2)
        try vScales.withUnsafeBytes { try vsBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        let vbBuf = try context.makeSharedBuffer(byteCount: vBiases.count * 2)
        try vBiases.withUnsafeBytes { try vbBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }

        for (keepArr, flagsRef, flagsFast) in [(denseKeep, UInt32(0), UInt32(3)), (sparseKeep, UInt32(0), UInt32(2))] {
            let keepBuf = try context.makeSharedBuffer(byteCount: keepArr.count)
            try keepArr.withUnsafeBytes { try keepBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
            let outRef = try context.makeSharedBuffer(byteCount: Hq * headDim * 4)
            let outFast = try context.makeSharedBuffer(byteCount: Hq * headDim * 4)

            func run(flags: UInt32, out: MTLBuffer) throws -> [Float] {
                let cmd = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
                let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
                var hqU = UInt32(Hq), hkvU = UInt32(Hkv), hdU = UInt32(headDim), visU = UInt32(visible), flU = flags
                enc.setComputePipelineState(context.qsaSparseAttentionDecodePSO)
                enc.setBuffer(qBuf, offset: 0, index: 0)
                enc.setBuffer(kBuf, offset: 0, index: 1)
                enc.setBuffer(ksBuf, offset: 0, index: 2)
                enc.setBuffer(kbBuf, offset: 0, index: 3)
                enc.setBuffer(vBuf, offset: 0, index: 4)
                enc.setBuffer(vsBuf, offset: 0, index: 5)
                enc.setBuffer(vbBuf, offset: 0, index: 6)
                enc.setBuffer(keepBuf, offset: 0, index: 7)
                enc.setBuffer(out, offset: 0, index: 8)
                enc.setBytes(&hqU, length: 4, index: 9)
                enc.setBytes(&hkvU, length: 4, index: 10)
                enc.setBytes(&hdU, length: 4, index: 11)
                enc.setBytes(&visU, length: 4, index: 12)
                enc.setBytes(&flU, length: 4, index: 13)
                enc.dispatchThreadgroups(
                    MTLSize(width: Hq, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                return Array(
                    UnsafeBufferPointer(start: out.contents().bindMemory(to: Float.self, capacity: Hq * headDim), count: Hq * headDim))
            }

            let refVals = try run(flags: flagsRef, out: outRef)
            let fastVals = try run(flags: flagsFast, out: outFast)
            XCTAssertEqual(
                fastVals, refVals, "8-way QSA sparse attention decode (flags=\(flagsFast)) must be 0-ULP bit-identical to 4-way reference")
        }
    }

    func testFusedTailSXHAndK1536SRAMGEMVAreZeroULPIdenticalToBaseQ8AndBF16() throws {
        let context = try MetalContext()

        // 1) Verify gemv_q8_g64_inline_bf16_tail with use_sxh = 1 (5 KiB FP16 SRAM, 4-row Q8) vs use_sxh = 0 (2-row global X)
        do {
            let K = 2560
            let q8Rows = 515 // exercises 4-row full blocks + non-multiple-of-4 tail!
            let bf0Rows = 13
            let bf1Rows = 12
            let groups = K / 64
            let tilesBytes = q8Rows * groups * 68
            let tilesBuf = try context.makeSharedBuffer(byteCount: tilesBytes)
            let tp = tilesBuf.contents().bindMemory(to: UInt8.self, capacity: tilesBytes)
            for r in 0..<q8Rows {
                for g in 0..<groups {
                    let base = (r * groups + g) * 68
                    for j in 0..<64 { tp[base + j] = UInt8((r * 17 + g * 13 + j * 7) & 0xFF) }
                    let sc = BF16.fromFloat(0.00390625 + Float((r + g) % 5) * 0.0009765625)
                    let bi = BF16.fromFloat(-0.25 + Float((r * 3 + g) % 7) * 0.0625)
                    tp[base + 64] = UInt8(sc & 0xFF)
                    tp[base + 65] = UInt8(sc >> 8)
                    tp[base + 66] = UInt8(bi & 0xFF)
                    tp[base + 67] = UInt8(bi >> 8)
                }
            }
            let bf0Buf = try context.makeSharedBuffer(byteCount: bf0Rows * K * 2)
            let bf1Buf = try context.makeSharedBuffer(byteCount: bf1Rows * K * 2)
            let b0p = bf0Buf.contents().bindMemory(to: UInt16.self, capacity: bf0Rows * K)
            let b1p = bf1Buf.contents().bindMemory(to: UInt16.self, capacity: bf1Rows * K)
            for i in 0..<(bf0Rows * K) { b0p[i] = BF16.fromFloat(Float((i * 11 % 19) - 9) * 0.03125) }
            for i in 0..<(bf1Rows * K) { b1p[i] = BF16.fromFloat(Float((i * 23 % 17) - 8) * 0.03125) }

            let xVals = (0..<K).map { i -> Float in Float(Float16(Float(((i * 31 + 3) % 41) - 20) * 0.0625)) }
            let xBuf = try context.makeSharedBuffer(byteCount: K * 4)
            try xVals.withUnsafeBytes { try xBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }

            let totalOut = q8Rows + bf0Rows + bf1Rows
            let yRef = try context.makeSharedBuffer(byteCount: totalOut * 4)
            let ySXH = try context.makeSharedBuffer(byteCount: totalOut * 4)

            let cmd = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            MetalOps.dispatchInlineQ8PlusBF16TailGEMV(
                context: context, encoder: enc,
                tiles: tilesBuf, q8Rows: q8Rows, q8YOffsetElements: 0, roundQ8Rows: 256,
                bf0: bf0Buf, bf0Rows: bf0Rows, bf0YOffsetElements: q8Rows, roundBF0Rows: 4,
                bf1: bf1Buf, bf1Rows: bf1Rows, bf1YOffsetElements: q8Rows + bf0Rows, roundBF1Rows: 0,
                x: xBuf, y: yRef, cols: K, xIsExactFP16: false
            )
            MetalOps.dispatchInlineQ8PlusBF16TailGEMV(
                context: context, encoder: enc,
                tiles: tilesBuf, q8Rows: q8Rows, q8YOffsetElements: 0, roundQ8Rows: 256,
                bf0: bf0Buf, bf0Rows: bf0Rows, bf0YOffsetElements: q8Rows, roundBF0Rows: 4,
                bf1: bf1Buf, bf1Rows: bf1Rows, bf1YOffsetElements: q8Rows + bf0Rows, roundBF1Rows: 0,
                x: xBuf, y: ySXH, cols: K, xIsExactFP16: true
            )
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()

            let refArr = Array(UnsafeBufferPointer(start: yRef.contents().bindMemory(to: Float.self, capacity: totalOut), count: totalOut))
            let sxhArr = Array(UnsafeBufferPointer(start: ySXH.contents().bindMemory(to: Float.self, capacity: totalOut), count: totalOut))
            for i in 0..<totalOut {
                XCTAssertEqual(sxhArr[i].bitPattern, refArr[i].bitPattern, "0-ULP mismatch at row \(i): got \(sxhArr[i]) vs \(refArr[i])")
            }
        }

        // 2) Verify gemv_q8_k1536_sram (6 KiB FP32 SRAM, 4-row Q8) vs base gemv_q8_g64_inline for arbitrary non-FP16 FP32 X
        for K in [128, 192, 1024, 1536] {
            let M = 517 // exercises full 4-row blocks + tail!
            let groups = K / 64
            let tilesBytes = M * groups * 68
            let tilesBuf = try context.makeSharedBuffer(byteCount: tilesBytes)
            let tp = tilesBuf.contents().bindMemory(to: UInt8.self, capacity: tilesBytes)
            for r in 0..<M {
                for g in 0..<groups {
                    let base = (r * groups + g) * 68
                    for j in 0..<64 { tp[base + j] = UInt8((r * 19 + g * 29 + j * 5) & 0xFF) }
                    let sc = BF16.fromFloat(0.0078125 + Float((r + g) % 4) * 0.001953125)
                    let bi = BF16.fromFloat(-0.5 + Float((r + g * 2) % 5) * 0.125)
                    tp[base + 64] = UInt8(sc & 0xFF)
                    tp[base + 65] = UInt8(sc >> 8)
                    tp[base + 66] = UInt8(bi & 0xFF)
                    tp[base + 67] = UInt8(bi >> 8)
                }
            }
            // Deliberately non-FP16-rounded FP32 numbers!
            let xVals = (0..<K).map { i -> Float in Float(i + 1) * 0.0012345679 - 0.7777777 }
            let xBuf = try context.makeSharedBuffer(byteCount: K * 4)
            try xVals.withUnsafeBytes { try xBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
            let yRef = try context.makeSharedBuffer(byteCount: M * 4)
            let yFast = try context.makeSharedBuffer(byteCount: M * 4)

            let cmd = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
            let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
            var mU = UInt32(M), kU = UInt32(K), rU = UInt32(128)
            enc.setComputePipelineState(context.gemvQ8InlinePSO)
            enc.setBuffer(tilesBuf, offset: 0, index: 0)
            enc.setBuffer(xBuf, offset: 0, index: 1)
            enc.setBuffer(yRef, offset: 0, index: 2)
            enc.setBytes(&mU, length: 4, index: 3)
            enc.setBytes(&kU, length: 4, index: 4)
            enc.setBytes(&rU, length: 4, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (M + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: tilesBuf, x: xBuf, y: yFast, rows: M, cols: K, roundFP16Rows: 128
            )
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()

            let refArr = Array(UnsafeBufferPointer(start: yRef.contents().bindMemory(to: Float.self, capacity: M), count: M))
            let fastArr = Array(UnsafeBufferPointer(start: yFast.contents().bindMemory(to: Float.self, capacity: M), count: M))
            for i in 0..<M {
                XCTAssertEqual(fastArr[i].bitPattern, refArr[i].bitPattern, "K=\(K) row \(i) 0-ULP mismatch")
            }
        }
    }

    func testPlanarMoE4RowSXHAndSRAMKernelsAreBitIdenticalTo2RowPlanar() throws {
        let context = try MetalContext()
        let K = 2560
        let groupsK = K / 64
        let slots: [(channels: Int, weight: Float, pad: UInt32)] = [
            (192, 0.375, 0),
            (128, 0.250, 1),
            (192, 0.200, 2),
            (130, 0.175, 3) // also exercises non-multiple-of-4 channel tail!
        ]
        let slotStride = 851_968
        let slab = try context.makeSharedBuffer(byteCount: slots.count * slotStride)
        let slabPtr = slab.contents().bindMemory(to: UInt8.self, capacity: slots.count * slotStride)
        for i in 0..<(slots.count * slotStride) {
            slabPtr[i] = UInt8((i * 29 + 11) & 0x7F)
        }
        // Keep BF16 scale/bias exponents finite and well-scaled in the planar metadata tail
        var descs: [FusedSliceDescriptor] = []
        var hiddenOff: UInt32 = 0
        var maxCh = 0
        for (idx, s) in slots.enumerated() {
            let base = idx * slotStride
            let ntGU = 2 * s.channels * groupsK
            let nt = ntGU + K * (s.channels / 64)
            let metaBase = base + nt * 32
            for t in 0..<nt {
                let scBits = BF16.fromFloat(0.015625 + Float(t % 7) * 0.00390625)
                let biBits = BF16.fromFloat(-0.0625 + Float(t % 5) * 0.015625)
                slabPtr[metaBase + t] = UInt8(scBits & 0xFF)
                slabPtr[metaBase + nt + t] = UInt8(scBits >> 8)
                slabPtr[metaBase + 2 * nt + t] = UInt8(biBits & 0xFF)
                slabPtr[metaBase + 3 * nt + t] = UInt8(biBits >> 8)
            }
            descs.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base),
                    downByteOffset: UInt64(base + ntGU * 32),
                    channelCount: UInt32(s.channels),
                    hiddenOffset: hiddenOff,
                    routingWeight: s.weight,
                    pad: s.pad
                ))
            hiddenOff += UInt32(s.channels)
            maxCh = max(maxCh, s.channels)
        }
        let descBuf = try context.makeSharedBuffer(byteCount: descs.count * MemoryLayout<FusedSliceDescriptor>.stride)
        try descs.withUnsafeBytes { try descBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
        // Exact FP16-rounded input X (matching scratchHCOut)
        let xVals = (0..<K).map { Float(Float16(Float((($0 * 7) % 19) - 9) * 0.0625)) }
        let xBuf = try context.makeSharedBuffer(byteCount: K * 4)
        try xVals.withUnsafeBytes { try xBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }

        let totalH = Int(hiddenOff)
        let hidRef = try context.makeSharedBuffer(byteCount: totalH * 4)
        let hidFast = try context.makeSharedBuffer(byteCount: totalH * 4)
        let outRef = try context.makeSharedBuffer(byteCount: K * 4)
        let outFast = try context.makeSharedBuffer(byteCount: K * 4)
        let perRef = try context.makeSharedBuffer(byteCount: slots.count * K * 4)
        let perFast = try context.makeSharedBuffer(byteCount: slots.count * K * 4)

        var slotsU = UInt32(slots.count), kU = UInt32(K)
        let cmd = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())
        // Reference 2-row + non-SRAM planar
        enc.setComputePipelineState(context.moeFusedGateUpSwiGLU2RowPlanarPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(hidRef, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (maxCh + 7) / 8, height: slots.count, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(context.moeFusedDownAccumPlanarPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(hidRef, offset: 0, index: 2)
        enc.setBuffer(outRef, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (K + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(context.moePerSlotDownQ4PlanarPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(hidRef, offset: 0, index: 2)
        enc.setBuffer(perRef, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (K + 15) / 16, height: slots.count, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        // Fast 4-row sxh + SRAM + simd8 metadata broadcast planar
        enc.setComputePipelineState(context.moeFusedGateUpSwiGLU4RowSXHPlanarPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(xBuf, offset: 0, index: 2)
        enc.setBuffer(hidFast, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (maxCh + 15) / 16, height: slots.count, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(context.moeFusedDownAccumPlanarSRAMPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(hidFast, offset: 0, index: 2)
        enc.setBuffer(outFast, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (K + 15) / 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.setComputePipelineState(context.moePerSlotDownQ4PlanarSRAMPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descBuf, offset: 0, index: 1)
        enc.setBuffer(hidFast, offset: 0, index: 2)
        enc.setBuffer(perFast, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (K + 15) / 16, height: slots.count, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let hR = Array(UnsafeBufferPointer(start: hidRef.contents().bindMemory(to: Float.self, capacity: totalH), count: totalH))
        let hF = Array(UnsafeBufferPointer(start: hidFast.contents().bindMemory(to: Float.self, capacity: totalH), count: totalH))
        XCTAssertEqual(hF, hR, "4-row sxh planar gate+up must be 0-ULP bit-identical to 2-row planar")

        let oR = Array(UnsafeBufferPointer(start: outRef.contents().bindMemory(to: Float.self, capacity: K), count: K))
        let oF = Array(UnsafeBufferPointer(start: outFast.contents().bindMemory(to: Float.self, capacity: K), count: K))
        XCTAssertEqual(oF, oR, "SRAM planar down_accum must be 0-ULP bit-identical to planar reference")

        let pR = Array(
            UnsafeBufferPointer(start: perRef.contents().bindMemory(to: Float.self, capacity: slots.count * K), count: slots.count * K))
        let pF = Array(
            UnsafeBufferPointer(start: perFast.contents().bindMemory(to: Float.self, capacity: slots.count * K), count: slots.count * K))
        XCTAssertEqual(pF, pR, "SRAM planar per_slot_down must be 0-ULP bit-identical to planar reference")
    }

    func testIndirectMegaCBMoEKernelsAreZeroULPIdenticalToDirectDispatches() throws {
        let context = try MetalContext()
        let K = 256
        let slots = [128, 192, 128, 192, 128]
        let maxCh = 192
        let sliceStride = 131_072
        let slab = try context.makeSharedBuffer(byteCount: slots.count * sliceStride)
        let slabPtr = slab.contents().assumingMemoryBound(to: UInt8.self)
        var rng = DistributedBackendRNG(seed: 707)

        var descs: [FusedSliceDescriptor] = []
        var hidOff: UInt32 = 0
        var weights: [Float] = []
        for (idx, ch) in slots.enumerated() {
            let ntGU = 2 * ch * (K / 64)
            let ntDown = K * (ch / 64)
            let nt = ntGU + ntDown
            let base = idx * sliceStride
            for b in 0..<(nt * 32) { slabPtr[base + b] = UInt8(rng.next() & 0xFF) }
            let metaBase = base + nt * 32
            for t in 0..<nt {
                let sc = BF16.fromFloat(0.01 + Float(rng.next() % 17) * 0.001)
                let bi = BF16.fromFloat(-0.08 + Float(rng.next() % 19) * 0.002)
                slabPtr[metaBase + t] = UInt8(sc & 0xFF)
                slabPtr[metaBase + nt + t] = UInt8((sc >> 8) & 0xFF)
                slabPtr[metaBase + 2 * nt + t] = UInt8(bi & 0xFF)
                slabPtr[metaBase + 3 * nt + t] = UInt8((bi >> 8) & 0xFF)
            }
            let w = 0.1 + Float(idx) * 0.05
            weights.append(w)
            descs.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base),
                    downByteOffset: UInt64(base + ntGU * 32),
                    channelCount: UInt32(ch),
                    hiddenOffset: hidOff,
                    routingWeight: w,
                    pad: UInt32(idx)
                ))
            hidOff += UInt32(ch)
        }
        let totalH = Int(hidOff)
        let descBuf = try context.makeSharedBuffer(byteCount: descs.count * MemoryLayout<FusedSliceDescriptor>.stride)
        try descs.withUnsafeBytes { try descBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }

        let xVals: [Float] = (0..<K).map { Float(Float16(Float(($0 % 23) - 11) * 0.125)) }
        let xBuf = try context.makeSharedBuffer(byteCount: K * 4)
        try xVals.withUnsafeBytes { try xBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }

        let sharedVals: [Float] = (0..<K).map { Float(($0 % 19) - 9) * 0.03 }
        let sharedBuf = try context.makeSharedBuffer(byteCount: K * 4)
        try sharedVals.withUnsafeBytes { try sharedBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }

        let hidDirect = try context.makeSharedBuffer(byteCount: totalH * 4)
        let outHitDirect = try context.makeSharedBuffer(byteCount: K * 4)
        let perSlotDirect = try context.makeSharedBuffer(byteCount: slots.count * K * 4)
        let outMissDirect = try context.makeSharedBuffer(byteCount: K * 4)

        let hidInd = try context.makeSharedBuffer(byteCount: totalH * 4)
        let outHitInd = try context.makeSharedBuffer(byteCount: K * 4)
        let perSlotInd = try context.makeSharedBuffer(byteCount: slots.count * K * 4)
        let outMissInd = try context.makeSharedBuffer(byteCount: K * 4)

        let indBuf = try context.makeSharedBuffer(byteCount: 16 * 12)
        let indPtr = indBuf.contents().assumingMemoryBound(to: UInt32.self)
        let guWidth = UInt32((maxCh + 7) / 8)
        let downTGs = UInt32((K + 15) / 16)
        let addTGs = UInt32((K + 255) / 256)
        // Hit grids
        indPtr[0] = guWidth
        indPtr[1] = UInt32(slots.count)
        indPtr[2] = 1
        indPtr[3] = downTGs
        indPtr[4] = 1
        indPtr[5] = 1
        indPtr[6] = addTGs
        indPtr[7] = 1
        indPtr[8] = 1
        // Miss Wave1 (3 slots) + Wave2 (2 slots) + Reduce
        indPtr[9] = guWidth
        indPtr[10] = 3
        indPtr[11] = 1
        indPtr[12] = downTGs
        indPtr[13] = 3
        indPtr[14] = 1
        indPtr[15] = guWidth
        indPtr[16] = 2
        indPtr[17] = 1
        indPtr[18] = downTGs
        indPtr[19] = 2
        indPtr[20] = 1
        indPtr[21] = addTGs
        indPtr[22] = 1
        indPtr[23] = 1
        // Zero-TG skip grids (8..9)
        for z in 24..<30 { indPtr[z] = 0 }

        let slotCntBuf = try context.makeSharedBuffer(byteCount: 16)
        let slotCntPtr = slotCntBuf.contents().assumingMemoryBound(to: UInt32.self)
        slotCntPtr[0] = UInt32(slots.count)
        slotCntPtr[1] = 0

        let wBuf = try context.makeSharedBuffer(byteCount: weights.count * 4)
        try weights.withUnsafeBytes { try wBuf.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }

        let cmd = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let enc = try XCTUnwrap(cmd.makeComputeCommandEncoder())

        // Direct Hit
        MetalOps.dispatchFusedSlicedMoE(
            context: context, encoder: enc, slab: slab, descriptors: descBuf,
            numSlots: slots.count, maxChannelCount: maxCh, x: xBuf, hidden: hidDirect,
            outVec: outHitDirect, hiddenDim: K, expertBits: 4, planarQ4: true
        )
        MetalOps.dispatchAddInplaceF32(context: context, encoder: enc, dst: outHitDirect, src: sharedBuf, count: K)

        // Direct Miss (3 resident + 2 missing + canonical reduce)
        let descStride = MemoryLayout<FusedSliceDescriptor>.stride
        MetalOps.dispatchPerSlotSlicedMoEQ4(
            context: context, encoder: enc, slab: slab, descriptors: descBuf, descriptorsOffset: 0,
            numSlots: 3, maxChannelCount: maxCh, x: xBuf, hidden: hidDirect,
            perSlotOut: perSlotDirect, hiddenDim: K, planarQ4: true
        )
        MetalOps.dispatchPerSlotSlicedMoEQ4(
            context: context, encoder: enc, slab: slab, descriptors: descBuf, descriptorsOffset: 3 * descStride,
            numSlots: 2, maxChannelCount: maxCh, x: xBuf, hidden: hidDirect,
            perSlotOut: perSlotDirect, hiddenDim: K, planarQ4: true
        )
        MetalOps.dispatchCanonicalMoEReduceShared(
            context: context, encoder: enc, perSlotOut: perSlotDirect, sharedDown: sharedBuf,
            outVec: outMissDirect, routingWeights: weights, totalSlots: slots.count, outDim: K
        )

        // Indirect Hit (+ skipped 0-TG indirect call proving it doesn't clobber outHitInd!)
        MetalOps.dispatchFusedSlicedMoEIndirect(
            context: context, encoder: enc, slab: slab, descriptors: descBuf, descriptorsOffset: 0,
            numSlotsBuf: slotCntBuf, numSlotsOffset: 0,
            indirectBuf: indBuf, gateUpIndirectOffset: 0, downIndirectOffset: 12,
            x: xBuf, hidden: hidInd, outVec: outHitInd, hiddenDim: K, planarQ4: true
        )
        MetalOps.dispatchAddInplaceF32Indirect(
            context: context, encoder: enc, dst: outHitInd, src: sharedBuf, count: K,
            indirectBuf: indBuf, indirectOffset: 24
        )
        MetalOps.dispatchCanonicalMoEReduceSharedIndirect(
            context: context, encoder: enc, perSlotOut: perSlotInd, sharedDown: sharedBuf,
            outVec: outHitInd, weightsBuf: wBuf, weightsOffset: 0,
            slotsBuf: slotCntBuf, slotsOffset: 4,
            indirectBuf: indBuf, indirectOffset: 8 * 12, outDim: K
        )

        // Indirect Miss (3 resident + 2 missing + dynamic canonical reduce)
        MetalOps.dispatchPerSlotSlicedMoEQ4Indirect(
            context: context, encoder: enc, slab: slab, descriptors: descBuf, descriptorsOffset: 0,
            indirectBuf: indBuf, gateUpIndirectOffset: 3 * 12, downIndirectOffset: 4 * 12,
            x: xBuf, hidden: hidInd, perSlotOut: perSlotInd, hiddenDim: K, planarQ4: true
        )
        MetalOps.dispatchPerSlotSlicedMoEQ4Indirect(
            context: context, encoder: enc, slab: slab, descriptors: descBuf, descriptorsOffset: 3 * descStride,
            indirectBuf: indBuf, gateUpIndirectOffset: 5 * 12, downIndirectOffset: 6 * 12,
            x: xBuf, hidden: hidInd, perSlotOut: perSlotInd, hiddenDim: K, planarQ4: true
        )
        MetalOps.dispatchCanonicalMoEReduceSharedIndirect(
            context: context, encoder: enc, perSlotOut: perSlotInd, sharedDown: sharedBuf,
            outVec: outMissInd, weightsBuf: wBuf, weightsOffset: 0,
            slotsBuf: slotCntBuf, slotsOffset: 0,
            indirectBuf: indBuf, indirectOffset: 7 * 12, outDim: K
        )

        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()

        let hitRefArr = Array(UnsafeBufferPointer(start: outHitDirect.contents().bindMemory(to: Float.self, capacity: K), count: K))
        let hitIndArr = Array(UnsafeBufferPointer(start: outHitInd.contents().bindMemory(to: Float.self, capacity: K), count: K))
        XCTAssertEqual(hitIndArr, hitRefArr, "Indirect Mega-CB Hit MoE must be 0.0-ULP bit-identical to direct Fused10 MoE")

        let missRefArr = Array(UnsafeBufferPointer(start: outMissDirect.contents().bindMemory(to: Float.self, capacity: K), count: K))
        let missIndArr = Array(UnsafeBufferPointer(start: outMissInd.contents().bindMemory(to: Float.self, capacity: K), count: K))
        XCTAssertEqual(missIndArr, missRefArr, "Indirect Mega-CB Miss MoE must be 0.0-ULP bit-identical to direct PerSlot+CanonicalReduce")
    }

    func testPreCommittedLayerAttnRouterSeesCPUInPlaceAllReduce() throws {
        // Regression test for Apple Silicon AGX mid-command-buffer cache coherence:
        // Stage 1 writes `attnBuf`, signals `gpuCompletionEvent`, CPU mutates `attnBuf` in-place
        // (`allReduceFP32Buffer`), signals `hostToGPUEvent`, and Stage 2 reads `attnBuf` in the
        // SAME pre-committed `MTLCommandBuffer`. Must use a retained CB + serial encoders so Stage 2
        // sees 0.0-ULP exact post-AllReduce bytes rather than stale Stage-1 GPU L2 cache lines.
        let context = try MetalContext()
        let count = 2560
        let attnBuf = try context.makeSharedBuffer(byteCount: count * 4)
        let gammaBuf = try context.makeSharedBuffer(byteCount: 4 * count * 2)
        let wideRef = try context.makeSharedBuffer(byteCount: 4 * count * 4)
        let widePre = try context.makeSharedBuffer(byteCount: 4 * count * 4)
        let normRef = try context.makeSharedBuffer(byteCount: 4 * count * 4)
        let normPre = try context.makeSharedBuffer(byteCount: 4 * count * 4)
        let logitsBuf = try context.makeSharedBuffer(byteCount: 4 * 4)

        let gPtr = gammaBuf.contents().bindMemory(to: UInt16.self, capacity: 4 * count)
        for i in 0..<(4 * count) { gPtr[i] = 0x3F80 } // 1.0 in BF16
        let lPtr = logitsBuf.contents().bindMemory(to: Float.self, capacity: 4)
        for s in 0..<4 { lPtr[s] = Float(s + 1) * 0.25 }
        let wRefPtr = wideRef.contents().bindMemory(to: Float.self, capacity: 4 * count)
        let wPrePtr = widePre.contents().bindMemory(to: Float.self, capacity: 4 * count)
        for i in 0..<(4 * count) {
            let v = Float((i % 29) - 14) * 0.0625
            wRefPtr[i] = v
            wPrePtr[i] = v
        }

        // Pre-commit 2-stage retained CB (`Stage 1 GPU write attnBuf -> signal -> CPU in-place *4 -> wait -> Stage 2 inject+norm`)
        let preCB = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let h1 = context.nextHostToGPUTicket()
        let g1 = context.nextGPUCompletionTicket()
        let h2 = context.nextHostToGPUTicket()
        preCB.encodeWaitForEvent(context.hostToGPUEvent, value: h1)
        let e1 = try XCTUnwrap(context.makeDecodeComputeEncoder(preCB))
        // Populate attnBuf on GPU via round_fp16_inplace after initial seed
        let aPtr = attnBuf.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { aPtr[i] = Float((i % 19) + 1) * 0.125 }
        MetalOps.dispatchRoundFP16Inplace(context: context, encoder: e1, buffer: attnBuf, count: count)
        e1.endEncoding()
        preCB.encodeSignalEvent(context.gpuCompletionEvent, value: g1)

        preCB.encodeWaitForEvent(context.hostToGPUEvent, value: h2)
        let e2 = try XCTUnwrap(context.makeDecodeComputeEncoder(preCB))
        MetalOps.dispatchHCWriteInjectAndRMSNorm(
            context: context, encoder: e2,
            wide: widePre, blockOut: attnBuf, logits: logitsBuf,
            gammaBF16: gammaBuf, out: normPre,
            hiddenDim: count, streams: 4, roundToFP16: false
        )
        e2.endEncoding()
        let rDone = context.encodeRouterReadySignal(into: preCB)
        preCB.commit()

        context.signalHostToGPU(h1)
        XCTAssertTrue(context.waitGPUCompletionEventValue(g1, fallbackCommandBuffer: preCB))
        // Simulate 4-rank CPU in-place AllReduce mutating `attnBuf` directly in unified RAM
        for i in 0..<count { aPtr[i] *= 4.0 }
        context.signalHostToGPU(h2)
        context.waitRouterTicket(rDone, fallbackCommandBuffer: preCB, isMidMegaCB: true)
        preCB.waitUntilCompleted()

        // Reference separate CB reading the post-AllReduce `attnBuf`
        let refCB = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let er = try XCTUnwrap(context.makeDecodeComputeEncoder(refCB))
        MetalOps.dispatchHCWriteInjectAndRMSNorm(
            context: context, encoder: er,
            wide: wideRef, blockOut: attnBuf, logits: logitsBuf,
            gammaBF16: gammaBuf, out: normRef,
            hiddenDim: count, streams: 4, roundToFP16: false
        )
        er.endEncoding()
        refCB.commit()
        refCB.waitUntilCompleted()

        let gotWide = Array(UnsafeBufferPointer(start: wPrePtr, count: 4 * count))
        let expWide = Array(UnsafeBufferPointer(start: wRefPtr, count: 4 * count))
        let gotNorm = Array(
            UnsafeBufferPointer(start: normPre.contents().bindMemory(to: Float.self, capacity: 4 * count), count: 4 * count))
        let expNorm = Array(
            UnsafeBufferPointer(start: normRef.contents().bindMemory(to: Float.self, capacity: 4 * count), count: 4 * count))
        XCTAssertEqual(gotWide, expWide, "Pre-committed Stage 2 must observe exact CPU in-place AllReduce updates")
        XCTAssertEqual(gotNorm, expNorm, "Pre-committed Stage 2 normedWide must match separate-CB reference at 0.0 ULP")
    }

    func testPreCommitAttnDoneEventDoesNotCollideWithMainCommitAndSpinWaitDuringMissLayer() throws {
        // Regression test for the monotonic `MTLSharedEvent` collision bug:
        // During Layer L's NVMe miss wait, `makeAndCommitLayerAttnRouterCB(layer: L+1)` pre-allocates
        // `preCommitAttnDoneTicket(L+1)` BEFORE Layer L submits `cb2` via `commitAndSpinWait`.
        // Because `preCommitAttnDoneEvent` is isolated from `gpuCompletionEvent`, `cb2` signaling
        // `gpuCompletionEvent` MUST NOT prematurely satisfy `waitPreCommitAttnDoneEventValue(L+1)`!
        let context = try MetalContext()
        let count = 2560
        let buf = try context.makeSharedBuffer(byteCount: count * 4)
        let ptr = buf.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { ptr[i] = 0 }

        // 1. Pre-allocate Layer L+1 pre-committed CB ticket BEFORE Layer L's cb2 commits!
        let preCB = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let hAttn = context.nextHostToGPUTicket()
        let gAttn = context.nextPreCommitAttnDoneTicket()
        preCB.encodeWaitForEvent(context.hostToGPUEvent, value: hAttn)
        let ePre = try XCTUnwrap(context.makeDecodeComputeEncoder(preCB))
        MetalOps.dispatchRoundFP16Inplace(context: context, encoder: ePre, buffer: buf, count: count)
        ePre.endEncoding()
        preCB.encodeSignalEvent(context.preCommitAttnDoneEvent, value: gAttn)

        // 2. Now Layer L commits cb2 via `commitAndSpinWait` (signaling `gpuCompletionEvent`)!
        let cb2 = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let e2 = try XCTUnwrap(context.makeDecodeComputeEncoder(cb2))
        MetalOps.dispatchAddInplaceF32(context: context, encoder: e2, dst: buf, src: buf, count: count)
        e2.endEncoding()
        XCTAssertTrue(context.commitAndSpinWait(cb2))

        // 3. `preCommitAttnDoneEvent` MUST STILL BE < gAttn before `preCB` runs!
        XCTAssertLessThan(
            context.preCommitAttnDoneEvent.signaledValue, gAttn,
            "cb2 commitAndSpinWait must NEVER advance preCommitAttnDoneEvent ahead of pre-encoded Layer L+1"
        )
        preCB.commit()
        context.signalHostToGPU(hAttn)
        XCTAssertTrue(context.waitPreCommitAttnDoneEventValue(gAttn, fallbackCommandBuffer: preCB))
        XCTAssertGreaterThanOrEqual(context.preCommitAttnDoneEvent.signaledValue, gAttn)
    }

    // MARK: - Dispatch and oracle helpers

    private func decodeGDNFusedProj(
        backend: DistributedBackend, weights: GDNFusedInProjWeight, x: [Float]
    ) throws -> [Float] {
        let xBuffer = try backend.context.makeSharedBuffer(byteCount: x.count * 4)
        try x.withUnsafeBytes { try xBuffer.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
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
        try x.withUnsafeBytes { try xBuffer.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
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
        try x.withUnsafeBytes { try xBuffer.contents().copyMemory(from: XCTUnwrap($0.baseAddress), byteCount: $0.count) }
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

    func gdnQkvTiles() -> [[UInt8]] {
        [
            DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 41),
            DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 42),
            DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 43)
        ]
    }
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
