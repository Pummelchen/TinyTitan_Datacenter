import Foundation
import Package
import TTDDv2
import TTDDv2Packer
import XCTest

final class V2PackagerCodecTests: XCTestCase {
    func testQ8G32TrunkSelectionRulesAndCosineGate() throws {
        // Must quantize: 2-D multiple-of-32 matrices including `wo_gate.weight`
        XCTAssertTrue(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.0.attention.wq.weight", shape: [768, 3072]))
        XCTAssertTrue(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.0.attention.wo_gate.weight", shape: [384, 3072]))
        XCTAssertTrue(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.5.routed_expert_up_proj.weight", shape: [3072, 192]))
        XCTAssertTrue(Q8G32Codec.shouldQuantizeTrunkTensor(name: "output.weight", shape: [65536, 3072]))

        // Must NOT quantize: routers `.gate.weight`, `w_beta`, `w_decay`, `conv1d`, `weights_proj`, 1-D norms
        XCTAssertFalse(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.5.gate.weight", shape: [512, 3072]))
        XCTAssertFalse(Q8G32Codec.shouldQuantizeTrunkTensor(name: "mtp_layers.0.gate.weight", shape: [512, 3072]))
        XCTAssertFalse(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.0.attention.w_beta.weight", shape: [18, 3072]))
        XCTAssertFalse(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.0.attention.w_decay.weight", shape: [6, 3072]))
        XCTAssertFalse(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.0.attention.q_conv1d.weight", shape: [768, 4]))
        XCTAssertFalse(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.5.attention.indexer.weights_proj.weight", shape: [4, 3072]))
        XCTAssertFalse(Q8G32Codec.shouldQuantizeTrunkTensor(name: "layers.0.attention.o_norm.weight", shape: [384]))
        XCTAssertFalse(Q8G32Codec.isTextTrunkTensor(name: "tok_embeddings.weight"))
        XCTAssertFalse(Q8G32Codec.isTextTrunkTensor(name: "vision_encoder.layers.0.wq.weight"))

        // Synthetic Gaussian-like matrix cosine >= 0.9997
        let rows = 64
        let cols = 256
        var weights = [Float](repeating: 0, count: rows * cols)
        var s: UInt64 = 0x1234_5678_9ABC_DEF0
        for i in 0..<weights.count {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            let u = Float(Int32(truncatingIfNeeded: s >> 32)) / Float(Int32.max)
            weights[i] = u * 0.25
        }
        let cos = weights.withUnsafeBufferPointer { wBuf in
            let (qs, sc) = Q8G32Codec.quantizePlanar(weights: wBuf, rows: rows, cols: cols)
            return qs.withUnsafeBufferPointer { qBuf in
                sc.withUnsafeBufferPointer { sBuf in
                    Q8G32Codec.cosineSimilarity(original: wBuf, qs: qBuf, scalesFP16: sBuf)
                }
            }
        }
        XCTAssertGreaterThanOrEqual(cos, 0.9997)
    }

    func testContiguousEmbedRowRoundTrip() throws {
        let cols = V2Constants.hiddenSize
        var row = [Float](repeating: 0, count: cols)
        for i in 0..<cols {
            row[i] = sinf(Float(i) * 0.031) * 0.15
        }
        var packed = [UInt8](repeating: 0, count: V2Constants.q8EmbedRowBytes)
        var decoded = [Float](repeating: 0, count: cols)
        row.withUnsafeBufferPointer { rBuf in
            packed.withUnsafeMutableBufferPointer { pBuf in
                Q8G32Codec.quantizeContiguousRow(row: rBuf, into: pBuf.baseAddress!)
            }
        }
        packed.withUnsafeBufferPointer { pBuf in
            decoded.withUnsafeMutableBufferPointer { dBuf in
                Q8G32Codec.dequantizeContiguousRow(src: pBuf.baseAddress!, cols: cols, into: dBuf.baseAddress!)
            }
        }
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0..<cols {
            dot += Double(row[i]) * Double(decoded[i])
            na += Double(row[i]) * Double(row[i])
            nb += Double(decoded[i]) * Double(decoded[i])
        }
        let cos = dot / (na.squareRoot() * nb.squareRoot())
        XCTAssertGreaterThanOrEqual(cos, 0.9998)
    }

    func test8x10BitPackUnpackExactRoundTrip() {
        let idx: [UInt16] = [0, 1023, 513, 257, 777, 42, 999, 682]
        var bytes = [UInt8](repeating: 0xAA, count: 10)
        var out = [UInt16](repeating: 0, count: 8)
        idx.withUnsafeBufferPointer { iBuf in
            bytes.withUnsafeMutableBufferPointer { bBuf in
                Hobbit2D32Codec.pack8x10Bit(iBuf.baseAddress!, into: bBuf.baseAddress!)
            }
        }
        bytes.withUnsafeBufferPointer { bBuf in
            out.withUnsafeMutableBufferPointer { oBuf in
                Hobbit2D32Codec.unpack8x10Bit(bBuf.baseAddress!, into: oBuf.baseAddress!)
            }
        }
        XCTAssertEqual(idx, out)
    }

    func testHobbit2D32EncodeDecodeAndCRC32OnSyntheticAndRealExpert250() throws {
        // 1. Synthetic MXFP4 record round-trip + CRC tamper check
        var synthetic = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        var rng: UInt64 = 0xCAFE_BABE_1337
        let totalBlocks = Hobbit2D32Layout.w1BlockCount + Hobbit2D32Layout.w2BlockCount
        for b in 0..<totalBlocks {
            let off = b * 17
            for i in 0..<16 {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                synthetic[off + i] = UInt8(truncatingIfNeeded: rng >> 40)
            }
            synthetic[off + 16] = 123 // 2^-4
        }

        var hist = [Double](repeating: 0, count: 65_536)
        synthetic.withUnsafeBufferPointer { rBuf in
            Hobbit2D32Codec.accumulateLayerHistogram(mxfp4Record: rBuf, into: &hist)
        }
        let (cb, map) = Hobbit2D32Codec.trainLayerCodebook4D(histogram: hist, iterations: 12)
        var slice = [UInt8](repeating: 0, count: Hobbit2D32Layout.sliceBytes)
        synthetic.withUnsafeBufferPointer { rBuf in
            cb.withUnsafeBufferPointer { cBuf in
                map.withUnsafeBufferPointer { mBuf in
                    slice.withUnsafeMutableBufferPointer { sBuf in
                        Hobbit2D32Codec.encodeExpertSlice(
                            mxfp4Record: rBuf,
                            codebookFP16: cBuf,
                            binToCentroid: mBuf,
                            into: sBuf
                        )
                    }
                }
            }
        }

        let decoded = try slice.withUnsafeBufferPointer { sBuf in
            try cb.withUnsafeBufferPointer { cBuf in
                try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: true)
            }
        }
        XCTAssertEqual(decoded.w1.count, 1024 * 768)
        XCTAssertEqual(decoded.w2.count, 768 * 1024)

        // Flip 1 bit and verify CRC32 rejects corruption
        slice[123] ^= 0x01
        XCTAssertThrowsError(
            try slice.withUnsafeBufferPointer { sBuf in
                try cb.withUnsafeBufferPointer { cBuf in
                    _ = try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: true)
                }
            }
        )

        // 2. If running on `node1`–`node4`, test live Expert #250 of Block 3 against the locked Variant-D gate!
        let modelRoot = URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-fast")
        guard FileManager.default.fileExists(atPath: modelRoot.appendingPathComponent("cluster.json").path) else {
            return
        }
        // Detect local rank (0..3)
        var localRank = 0
        for r in 0..<4 {
            if FileManager.default.fileExists(atPath: modelRoot.appendingPathComponent("node\(r + 1)/manifest.json").path) {
                localRank = r
                break
            }
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: modelRoot,
            rank: localRank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        var realHist = [Double](repeating: 0, count: 65_536)
        for e in stride(from: 0, to: 512, by: 16) {
            let rec = [UInt8](try reader.readExpertRecord(kind: .routed, block: 3, expert: e))
            rec.withUnsafeBufferPointer { Hobbit2D32Codec.accumulateLayerHistogram(mxfp4Record: $0, into: &realHist) }
        }
        let (realCB, realMap) = Hobbit2D32Codec.trainLayerCodebook4D(histogram: realHist, iterations: 12)
        let exp250Data = try reader.readExpertRecord(kind: .routed, block: 3, expert: 250)
        let exp250Bytes = [UInt8](exp250Data)
        var exp250Slice = [UInt8](repeating: 0, count: Hobbit2D32Layout.sliceBytes)
        exp250Bytes.withUnsafeBufferPointer { rBuf in
            realCB.withUnsafeBufferPointer { cBuf in
                realMap.withUnsafeBufferPointer { mBuf in
                    exp250Slice.withUnsafeMutableBufferPointer { sBuf in
                        Hobbit2D32Codec.encodeExpertSlice(
                            mxfp4Record: rBuf,
                            codebookFP16: cBuf,
                            binToCentroid: mBuf,
                            into: sBuf
                        )
                    }
                }
            }
        }
        let exact250 = try Mistral5NanoMXFP4.decodeRecord(exp250Data)
        let dec250 = try exp250Slice.withUnsafeBufferPointer { sBuf in
            try realCB.withUnsafeBufferPointer { cBuf in
                try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: true)
            }
        }
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0..<exact250.w1.count {
            dot += Double(exact250.w1[i]) * Double(dec250.w1[i])
            na += Double(exact250.w1[i]) * Double(exact250.w1[i])
            nb += Double(dec250.w1[i]) * Double(dec250.w1[i])
        }
        for i in 0..<exact250.w2.count {
            dot += Double(exact250.w2[i]) * Double(dec250.w2[i])
            na += Double(exact250.w2[i]) * Double(exact250.w2[i])
            nb += Double(dec250.w2[i]) * Double(dec250.w2[i])
        }
        let wCos = dot / (na.squareRoot() * nb.squareRoot())
        let nRatio = nb.squareRoot() / na.squareRoot()
        XCTAssertGreaterThanOrEqual(wCos, 0.965)
        XCTAssertGreaterThanOrEqual(nRatio, 0.995)
        XCTAssertLessThanOrEqual(nRatio, 1.005)
    }

    func testQ8G32ColumnSliceAndValidation() throws {
        let rows = 2
        let cols = 64
        var sourceWords = [UInt16](repeating: 0, count: rows * cols)
        let patterns: [UInt16] = [0x3F80, 0x4000, 0xBF80, 0x0000] // 1, 2, -1, 0
        for index in sourceWords.indices {
            sourceWords[index] = patterns[index % patterns.count]
        }
        var bytes = [UInt8](repeating: 0, count: rows * cols * 2)
        for index in sourceWords.indices {
            bytes[2 * index] = UInt8(truncatingIfNeeded: sourceWords[index])
            bytes[2 * index + 1] = UInt8(truncatingIfNeeded: sourceWords[index] >> 8)
        }
        let result = try bytes.withUnsafeBytes { raw in
            try Q8G32Quantizer.quantizeTrunkMatrix(
                bf16Bytes: raw,
                rows: rows,
                cols: cols,
                columnSlice: 32..<64
            )
        }
        XCTAssertEqual(result.qs.count, rows * 32)
        XCTAssertEqual(result.scalesFP16.count, rows)
        XCTAssertGreaterThanOrEqual(result.cosine, 0.9997)
        XCTAssertThrowsError(
            try bytes.withUnsafeBytes { raw in
                try Q8G32Quantizer.quantizeTrunkMatrix(
                    bf16Bytes: raw,
                    rows: rows,
                    cols: cols,
                    columnSlice: 60..<70
                )
            }
        )
    }

    func testSparseCodebookInitializationIsDeterministicAndUsesZeroWeightBins() {
        var histogram = [Double](repeating: 0, count: 65_536)
        histogram[65_535] = 4.0
        histogram[0] = 1.0
        let first = Hobbit2D32Codec.trainLayerCodebook4D(histogram: histogram, iterations: 12)
        let second = Hobbit2D32Codec.trainLayerCodebook4D(histogram: histogram, iterations: 12)
        XCTAssertEqual(first.codebookFP16.count, 4_096)
        XCTAssertEqual(first.binToCentroid.count, 65_536)
        XCTAssertGreaterThan(Set(first.codebookFP16).count, 1)
        XCTAssertEqual(first.codebookFP16, second.codebookFP16)
        XCTAssertEqual(first.binToCentroid, second.binToCentroid)
    }

    func test10BitPackUnpackEveryValueAtEveryPosition() {
        for position in 0..<8 {
            for value in 0..<1_024 {
                var indices = [UInt16](repeating: 0, count: 8)
                for lane in 0..<8 {
                    indices[lane] = UInt16((lane * 137 + value) & 1_023)
                }
                indices[position] = UInt16(value)
                var bytes = [UInt8](repeating: 0, count: 10)
                var decoded = [UInt16](repeating: 0, count: 8)
                indices.withUnsafeBufferPointer { input in
                    bytes.withUnsafeMutableBufferPointer { output in
                        Hobbit2D32Codec.pack8x10Bit(input.baseAddress!, into: output.baseAddress!)
                    }
                }
                bytes.withUnsafeBufferPointer { input in
                    decoded.withUnsafeMutableBufferPointer { output in
                        Hobbit2D32Codec.unpack8x10Bit(input.baseAddress!, into: output.baseAddress!)
                    }
                }
                XCTAssertEqual(decoded, indices, "position=\(position), value=\(value)")
            }
        }
    }
}
