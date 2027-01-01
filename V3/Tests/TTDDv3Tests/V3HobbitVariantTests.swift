import Darwin
import Foundation
import Metal
import MetalBackendV2
import Mistral5Nano
import Package
import XCTest
@testable import TTDDv3

final class V3HobbitVariantTests: XCTestCase {
    func testVariantLayoutsMatchBakeoffSliceSizes() {
        XCTAssertEqual(HobbitVariantLayout.d.sliceBytes, 557_056)
        XCTAssertEqual(HobbitVariantLayout.g.sliceBytes, 606_208)
        XCTAssertEqual(HobbitVariantLayout.e.sliceBytes, 655_360)
        XCTAssertEqual(HobbitVariantLayout.d.centroidCount, 1_024)
        XCTAssertEqual(HobbitVariantLayout.g.centroidCount, 2_048)
        XCTAssertEqual(HobbitVariantLayout.e.centroidCount, 4_096)
        XCTAssertEqual(HobbitVariantLayout.d.codebookLayerBytes, 8_192)
        XCTAssertEqual(HobbitVariantLayout.g.codebookLayerBytes, 16_384)
        XCTAssertEqual(HobbitVariantLayout.e.codebookLayerBytes, 32_768)
        XCTAssertEqual(HobbitVariantLayout.d.w1IndicesOffset, 0)
        XCTAssertEqual(HobbitVariantLayout.d.w2IndicesOffset, 245_760)
        XCTAssertEqual(HobbitVariantLayout.g.w2IndicesOffset, 270_336)
        XCTAssertEqual(HobbitVariantLayout.e.w2IndicesOffset, 294_912)
        XCTAssertEqual(HobbitVariantLayout.d.w1ScalesOffset, 491_520)
        XCTAssertEqual(HobbitVariantLayout.g.w1ScalesOffset, 540_672)
        XCTAssertEqual(HobbitVariantLayout.e.w1ScalesOffset, 589_824)
        XCTAssertEqual(HobbitVariantLayout.d.w1GainsOffset, 550_912)
        XCTAssertEqual(HobbitVariantLayout.g.w1GainsOffset, 600_064)
        XCTAssertEqual(HobbitVariantLayout.e.w1GainsOffset, 649_216)
        XCTAssertEqual(HobbitVariantLayout.d.headerOffset, 554_624)
        XCTAssertEqual(HobbitVariantLayout.g.headerOffset, 603_776)
        XCTAssertEqual(HobbitVariantLayout.e.headerOffset, 652_928)
    }

    func testGenericPackUnpackRoundTripAndDCompatibility() {
        var rng: UInt32 = 0xABCD1234
        func next() -> UInt16 { rng = rng &* 1_664_525 &+ 1_013_904_223; return UInt16((rng >> 16) & 0xFFFF) }
        for bits in [10, 11, 12] {
            let bytes = (8 * bits + 7) / 8
            let mask = UInt16((1 << bits) - 1)
            var src = [UInt16](repeating: 0, count: 8)
            for _ in 0..<64 {
                for i in 0..<8 { src[i] = next() & mask }
                var packed = [UInt8](repeating: 0, count: bytes)
                packed.withUnsafeMutableBufferPointer { p in
                    src.withUnsafeBufferPointer { s in
                        Hobbit2D32Codec.pack8Indices(s.baseAddress!, bits: bits, into: p.baseAddress!)
                    }
                }
                var out = [UInt16](repeating: 0, count: 8)
                packed.withUnsafeBufferPointer { p in
                    out.withUnsafeMutableBufferPointer { o in
                        Hobbit2D32Codec.unpack8Indices(p.baseAddress!, bits: bits, into: o.baseAddress!)
                    }
                }
                XCTAssertEqual(out, src, "bits=\(bits)")
                if bits == 10 {
                    var old = [UInt8](repeating: 0, count: 10)
                    src.withUnsafeBufferPointer { s in
                        old.withUnsafeMutableBufferPointer { p in
                            Hobbit2D32Codec.pack8x10Bit(s.baseAddress!, into: p.baseAddress!)
                        }
                    }
                    XCTAssertEqual(packed, old, "D 10-bit packing must match legacy layout")
                }
            }
        }
    }

    func testEncodeDecodeVariantGAndE() throws {
        // Build a synthetic valid MXFP4 expert record (mostly patterned nibbles/scales).
        var rec = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        for i in 0..<rec.count {
            let p = i % 17
            rec[i] = p == 16 ? UInt8((i / 17) % 8 + 124) : UInt8((i &* 37 &+ 11) & 0xFF)
        }
        let pts = Hobbit2D32Codec.points4D
        for variant in [HobbitVariantLayout.g, HobbitVariantLayout.e] {
            let K = variant.centroidCount
            var cb = [UInt16](repeating: 0, count: K * 4)
            for k in 0..<K {
                let bin = (k * 17) % 65_536
                for d in 0..<4 {
                    cb[k * 4 + d] = Hobbit2D32Codec.roundFP16(pts[bin * 4 + d]).bitPattern
                }
            }
            var map = [UInt16](repeating: 0, count: 65_536)
            for b in 0..<65_536 { map[b] = UInt16(b % K) }
            var slice = [UInt8](repeating: 0, count: variant.sliceBytes)
            rec.withUnsafeBufferPointer { r in
                cb.withUnsafeBufferPointer { c in
                    map.withUnsafeBufferPointer { m in
                        slice.withUnsafeMutableBufferPointer { o in
                            Hobbit2D32Codec.encodeExpertSlice(
                                mxfp4Record: r, codebookFP16: c, binToCentroid: m, into: o,
                                variant: variant
                            )
                        }
                    }
                }
            }
            var decoded: (w1: [Float], w2: [Float])?
            slice.withUnsafeBufferPointer { s in
                cb.withUnsafeBufferPointer { c in
                    decoded = try? Hobbit2D32Codec.decodeReference(slice: s, codebookFP16: c, verifyCRC: true, variant: variant)
                }
            }
            let d = try XCTUnwrap(decoded, "variant \(variant.name) decode failed")
            XCTAssertEqual(d.w1.count, 1_024 * 768)
            XCTAssertEqual(d.w2.count, 768 * 1_024)
            XCTAssertTrue(d.w1.allSatisfy { $0.isFinite })
            XCTAssertTrue(d.w2.allSatisfy { $0.isFinite })
            let norm = d.w1.reduce(Float(0)) { $0 + $1 * $1 }
            XCTAssertGreaterThan(norm, 0, "variant \(variant.name) decoded zero weights")
        }
    }
    func testVariantShaderDecodeMatchesCPUReference() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        var rec = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        for i in 0..<rec.count {
            let p = i % 17
            rec[i] = p == 16 ? UInt8((i / 17) % 8 + 124) : UInt8((i &* 37 &+ 11) & 0xFF)
        }
        let pts = Hobbit2D32Codec.points4D
        for variant in [HobbitVariantLayout.g, HobbitVariantLayout.e] {
            let K = variant.centroidCount
            var cb = [UInt16](repeating: 0, count: K * 4)
            for k in 0..<K {
                let bin = (k * 17) % 65_536
                for d in 0..<4 { cb[k * 4 + d] = Hobbit2D32Codec.roundFP16(pts[bin * 4 + d]).bitPattern }
            }
            var map = [UInt16](repeating: 0, count: 65_536)
            for b in 0..<65_536 { map[b] = UInt16(b % K) }
            var slice = [UInt8](repeating: 0, count: variant.sliceBytes)
            rec.withUnsafeBufferPointer { r in
                cb.withUnsafeBufferPointer { c in
                    map.withUnsafeBufferPointer { m in
                        slice.withUnsafeMutableBufferPointer { o in
                            Hobbit2D32Codec.encodeExpertSlice(mxfp4Record: r, codebookFP16: c, binToCentroid: m, into: o, variant: variant)
                        }
                    }
                }
            }
            let cpuDecoded = try slice.withUnsafeBufferPointer { sBuf in
                try cb.withUnsafeBufferPointer { cBuf in
                    try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: true, variant: variant)
                }
            }
            let source = V2ShaderLibrary.bootstrapSource + "\n\n" + BimodalLatentMoEShaders.source(for: HobbitShaderVariant(centroidCount: variant.centroidCount, indexBits: variant.indexBits, packedBlockBytes: variant.packedBlockBytes, w2IndicesOffset: variant.w2IndicesOffset, w1ScalesOffset: variant.w1ScalesOffset, w2ScalesOffset: variant.w2ScalesOffset, w1OutliersOffset: variant.w1OutliersOffset, w2OutliersOffset: variant.w2OutliersOffset, w1GainsOffset: variant.w1GainsOffset, w2GainsOffset: variant.w2GainsOffset))
            let lib = try device.makeLibrary(source: source, options: nil)
            let pso = try device.makeComputePipelineState(function: try XCTUnwrap(lib.makeFunction(name: "v2_decode_hobbit2d32_reference_test")))
            let sliceBuf = device.makeBuffer(bytes: slice, length: slice.count, options: .storageModeShared)!
            // 29 layer codebooks (0..27 = variant codebook repeated; layer 28 unused here).
            var cbFull: [UInt16] = []
            cbFull.reserveCapacity(29 * cb.count)
            for _ in 0..<29 { cbFull.append(contentsOf: cb) }
            let cbBuf = device.makeBuffer(bytes: cbFull, length: cbFull.count * 2, options: .storageModeShared)!
            let outW1 = device.makeBuffer(length: 1024 * 768 * 4, options: .storageModeShared)!
            let outW2 = device.makeBuffer(length: 768 * 1024 * 4, options: .storageModeShared)!
            let cmd = queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            enc.setComputePipelineState(pso)
            enc.setBuffer(sliceBuf, offset: 0, index: 0)
            enc.setBuffer(cbBuf, offset: 0, index: 1)
            enc.setBuffer(outW1, offset: 0, index: 2)
            enc.setBuffer(outW2, offset: 0, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            XCTAssertEqual(cmd.status, .completed, "variant \(variant.name) shader failed: \(String(describing: cmd.error))")
            let g1 = outW1.contents().bindMemory(to: Float.self, capacity: 1024 * 768)
            let g2 = outW2.contents().bindMemory(to: Float.self, capacity: 768 * 1024)
            var maxDiff: Float = 0
            for i in 0..<cpuDecoded.w1.count { maxDiff = max(maxDiff, abs(g1[i] - cpuDecoded.w1[i])) }
            for i in 0..<cpuDecoded.w2.count { maxDiff = max(maxDiff, abs(g2[i] - cpuDecoded.w2[i])) }
            print("V3-HOBBIT-VARIANT-SHADER \(variant.name) maxDiff=\(maxDiff)")
            XCTAssertLessThan(maxDiff, 1e-4, "variant \(variant.name) shader decode mismatch")
        }
    }
    func testVariantModelLoadAndPipelineCompile() throws {
        guard V3VariantRuntime.isVariant else {
            throw XCTSkip("set TTDD_V3_HOBBIT_VARIANT=G|E to exercise variant arena load")
        }
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal unavailable")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let loaded = try V2ArtifactLoader.loadNode(
            device: device,
            v2RootDirectory: v2Root,
            rank: 0,
            options: V2ArtifactLoader.Options(
                verifyDigests: false,
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: false
            )
        )
        let exec = try V2MacroBlockExecutor(device: device)
        let profile = V2MemoryArena.ArenaProfile.baseline4032
        print("V3-VARIANT-LOAD name=\(V3VariantRuntime.name) slice=\(V3VariantRuntime.sliceBytes) t1=\(profile.adaptiveTier1HobbitSlots) t2=\(profile.tier2PosixExpertSlots) expBytes=\(profile.expertArenaBytes) cbOff=\(loaded.trunkLayout.codebooksOffsetInTrunk) source=\(loaded.expertsTailURL.path) mtpOff=\(loaded.arena.pinnedMTPHobbitBufferOffset)")
        XCTAssertEqual(profile.adaptiveTier1HobbitSlots, V2MemoryArena.v3AllHobbitAdaptiveTier1Slots)
        XCTAssertLessThanOrEqual(profile.expertArenaBytes, V2MemoryArena.expertArenaBytes)
        XCTAssertNotNil(exec.moePipelines)
        // Verify the active variant codebook bytes landed at the expected trunk-buffer offset
        // and the appended 29th D codebook sits at `28 * variant.codebookLayerBytes`.
        let nodeDir = v2Root.appendingPathComponent("node1", isDirectory: true)
        let cbURL = try XCTUnwrap(V2MemoryArena.resolveVariantCodebookSource(nodeDir: nodeDir))
        let cbData = try Data(contentsOf: cbURL)
        let cbBase = loaded.arena.trunkBuffer.contents().advanced(by: loaded.trunkLayout.codebooksOffsetInTrunk)
        let mtpOffset = 28 * V3VariantRuntime.codebookLayerBytes
        let mtpData = cbData.subdata(in: mtpOffset..<(mtpOffset + V2Constants.codebook4DLayerBytes))
        let actual = Data(bytes: cbBase.advanced(by: mtpOffset), count: V2Constants.codebook4DLayerBytes)
        XCTAssertEqual(actual, mtpData)
        let firstLayer = cbData.subdata(in: 0..<(4 * 8))
        let actualFirst = Data(bytes: cbBase, count: 4 * 8)
        XCTAssertEqual(actualFirst, firstLayer)
    }
    private static func f32ToBF16Bits(_ v: Float) -> UInt16 {
        let b = v.bitPattern
        if (b & 0x7FFF_FFFF) > 0x7F80_0000 { return UInt16((b >> 16) | 0x0040) }
        let lsb = (b >> 16) & 1
        return UInt16((b + 0x7FFF + lsb) >> 16)
    }

    func testProductionMoEDecodeMatchesCPUReference() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        var rec = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        for i in 0..<rec.count {
            let p = i % 17
            rec[i] = p == 16 ? UInt8((i / 17) % 8 + 124) : UInt8((i &* 37 &+ 11) & 0xFF)
        }
        let pts = Hobbit2D32Codec.points4D
        for variant in [HobbitVariantLayout.d, HobbitVariantLayout.g] {
            let K = variant.centroidCount
            var cb = [UInt16](repeating: 0, count: K * 4)
            for k in 0..<K {
                let bin = (k * 17) % 65_536
                for d in 0..<4 { cb[k * 4 + d] = Hobbit2D32Codec.roundFP16(pts[bin * 4 + d]).bitPattern }
            }
            var map = [UInt16](repeating: 0, count: 65_536)
            for b in 0..<65_536 { map[b] = UInt16(b % K) }
            var slice = [UInt8](repeating: 0, count: variant.sliceBytes)
            rec.withUnsafeBufferPointer { r in
                cb.withUnsafeBufferPointer { c in
                    map.withUnsafeBufferPointer { m in
                        slice.withUnsafeMutableBufferPointer { o in
                            Hobbit2D32Codec.encodeExpertSlice(mxfp4Record: r, codebookFP16: c, binToCentroid: m, into: o, variant: variant)
                        }
                    }
                }
            }
            let cpuDecoded = try slice.withUnsafeBufferPointer { sBuf in
                try cb.withUnsafeBufferPointer { cBuf in
                    try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: true, variant: variant)
                }
            }
            let sv = HobbitShaderVariant(
                centroidCount: variant.centroidCount, indexBits: variant.indexBits,
                packedBlockBytes: variant.packedBlockBytes, w2IndicesOffset: variant.w2IndicesOffset,
                w1ScalesOffset: variant.w1ScalesOffset, w2ScalesOffset: variant.w2ScalesOffset,
                w1OutliersOffset: variant.w1OutliersOffset, w2OutliersOffset: variant.w2OutliersOffset,
                w1GainsOffset: variant.w1GainsOffset, w2GainsOffset: variant.w2GainsOffset
            )
            let bimodalSource = variant.name == "D" ? BimodalLatentMoEShaders.source : BimodalLatentMoEShaders.source(for: sv)
            let shaderLib = try V2ShaderLibrary(device: device, extraSources: [bimodalSource])
            let moePSO = try BimodalLatentMoEPipelines(shaderLibrary: shaderLib)

            let M = 1
            let topIDs = [UInt16](0..<10)
            let topWts = [Float](repeating: 0.316, count: 10)
            let spine = [UInt8](repeating: 1, count: 1)
            let zF: [Float] = (0..<768).map { i in sinf(Float(i) * 0.031) * 0.25 }
            let zBF: [UInt16] = zF.map { Self.f32ToBF16Bits($0) }
            let zExact: [Float] = zBF.map { Float(bitPattern: UInt32($0) << 16) }

            // CPU oracle for 10 identical-slice experts with weight 0.316 each.
            var h = [Float](repeating: 0, count: 1024)
            for r in 0..<1024 {
                var acc: Float = 0
                let base = r * 768
                for j in 0..<768 { acc += cpuDecoded.w1[base + j] * zExact[j] }
                let clamped = 16 * tanhf(acc * 0.0625)
                let rv = max(0, clamped)
                h[r] = rv * rv
            }
            var y = [Float](repeating: 0, count: 768)
            for r in 0..<768 {
                var acc: Float = 0
                let base = r * 1024
                for j in 0..<1024 { acc += cpuDecoded.w2[base + j] * h[j] }
                y[r] = acc * 0.316
            }
            // 10 pairs each multiply by effectiveWts 0.316 in w2; CPU y already included 0.316 per expert;
            // combine sums 10 experts -> 10 * y.

            // Build descriptors: experts 0..9 each point at same slice offset 0.
            var descs = [BimodalLatentMoEShaders.ExpertSlotDescriptor](
                repeating: BimodalLatentMoEShaders.ExpertSlotDescriptor(arenaByteOffset: 0, format: 0),
                count: 512
            )
            for e in 0..<10 {
                descs[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                    arenaByteOffset: 0,
                    format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
                )
            }
            let sliceBuf = device.makeBuffer(bytes: slice, length: slice.count, options: .storageModeShared)!
            var cbFull: [UInt16] = []
            cbFull.reserveCapacity(29 * cb.count)
            for _ in 0..<29 { cbFull.append(contentsOf: cb) }
            let cbBuf = device.makeBuffer(bytes: cbFull, length: cbFull.count * 2, options: .storageModeShared)!
            let idBuf = device.makeBuffer(bytes: topIDs, length: topIDs.count * 2, options: .storageModeShared)!
            let wtBuf = device.makeBuffer(bytes: topWts, length: topWts.count * 4, options: .storageModeShared)!
            let spBuf = device.makeBuffer(bytes: spine, length: 1, options: .storageModeShared)!
            let descBuf = device.makeBuffer(bytes: descs, length: descs.count * MemoryLayout<BimodalLatentMoEShaders.ExpertSlotDescriptor>.stride, options: .storageModeShared)!
            let zBuf = device.makeBuffer(bytes: zBF, length: zBF.count * 2, options: .storageModeShared)!
            let pairsBuf = device.makeBuffer(length: 10 * 4, options: .storageModeShared)!
            let effWtBuf = device.makeBuffer(length: 10 * 4, options: .storageModeShared)!
            let bucketsBuf = device.makeBuffer(length: 16 * MemoryLayout<BimodalLatentMoEShaders.ActiveExpertBucket>.stride, options: .storageModeShared)!
            let numActBuf = device.makeBuffer(length: 64, options: .storageModeShared)!
            let intermBuf = device.makeBuffer(length: 10 * 1024 * 4, options: .storageModeShared)!
            let pairOutBuf = device.makeBuffer(length: 10 * 768 * 4, options: .storageModeShared)!
            let outBuf = device.makeBuffer(length: 768 * 2, options: .storageModeShared)!

            let cmd = queue.makeCommandBuffer()!
            let enc = cmd.makeComputeCommandEncoder()!
            var mU32 = UInt32(M)
            // Fresh radix bucket each layer, matching production.
            for layer in 0..<28 {
                enc.setComputePipelineState(moePSO.radixBucket512PSO)
                enc.setBuffer(idBuf, offset: 0, index: 0)
                enc.setBuffer(wtBuf, offset: 0, index: 1)
                enc.setBuffer(spBuf, offset: 0, index: 2)
                enc.setBuffer(descBuf, offset: 0, index: 3)
                enc.setBuffer(pairsBuf, offset: 0, index: 4)
                enc.setBuffer(effWtBuf, offset: 0, index: 5)
                enc.setBuffer(bucketsBuf, offset: 0, index: 6)
                enc.setBuffer(numActBuf, offset: 0, index: 7)
                enc.setBytes(&mU32, length: 4, index: 8)
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
                let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: M, layerCodebookIndex: layer)
                moePSO.encodeSplitRoutedW1W2IndirectAuto(
                    encoder: enc,
                    expertArenaBuf: sliceBuf,
                    codebooksBuf: cbBuf, codebooksOffset: 0,
                    zLatentBuf: zBuf, zLatentOffset: 0,
                    activeBucketsBuf: bucketsBuf, activeBucketsOffset: 0,
                    compactedPairsBuf: pairsBuf, compactedPairsOffset: 0,
                    effectiveWeightsBuf: effWtBuf, effectiveWeightsOffset: 0,
                    intermBuf: intermBuf, intermOffset: 0,
                    pairLatentOutBuf: pairOutBuf, pairLatentOutOffset: 0,
                    indirectArgsBuf: numActBuf,
                    w1IndirectOffset: 8, w2IndirectOffset: 20,
                    params: dp
                )
                enc.memoryBarrier(scope: .buffers)
                enc.setComputePipelineState(moePSO.combineTop10PSO)
                enc.setBuffer(pairOutBuf, offset: 0, index: 0)
                enc.setBuffer(effWtBuf, offset: 0, index: 1)
                enc.setBuffer(outBuf, offset: 0, index: 2)
                enc.setBytes(&mU32, length: 4, index: 3)
                enc.dispatchThreadgroups(MTLSize(width: 768 / 64, height: M, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                enc.memoryBarrier(scope: .buffers)
            }
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            XCTAssertEqual(cmd.status, .completed, "variant \(variant.name) production MoE failed: \(String(describing: cmd.error))")
            let outPtr = outBuf.contents().bindMemory(to: UInt16.self, capacity: 768)
            var maxAbs: Float = 0
            var dot: Float = 0, na: Float = 0, nb: Float = 0
            for i in 0..<768 {
                let g = Float(bitPattern: UInt32(outPtr[i]) << 16)
                let c = Float(bitPattern: UInt32(Self.f32ToBF16Bits(10 * y[i])) << 16)
                maxAbs = max(maxAbs, abs(g - c))
                dot += g * c; na += g * g; nb += c * c
            }
            let cos = dot / (sqrtf(na) * sqrtf(nb) + 1e-12)
            print("V3-PRODUCTION-MOE \(variant.name) maxAbs=\(maxAbs) cos=\(cos) gpu0=\(Float(bitPattern: UInt32(outPtr[0]) << 16)) cpu0=\(10 * y[0])")
            XCTAssertGreaterThan(cos, 0.999, "variant \(variant.name) production MoE decode mismatch (cos=\(cos), maxAbs=\(maxAbs))")
            XCTAssertLessThan(maxAbs, 0.05, "variant \(variant.name) production MoE maxAbs=\(maxAbs)")
        }
    }
    func testVariantArtifactWeightCosineVsSourceMXFP4() throws {
        guard V3VariantRuntime.isVariant else {
            throw XCTSkip("set TTDD_V3_HOBBIT_VARIANT=G|E")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let reader = try Mistral5NanoPackageReader(rootDirectory: srcRoot, rank: 0, expectedManifestDigest: nil, verifyFileDigests: false)
        let geom = try Mistral5NanoModelGeometry(reader: reader)
        let nodeName = reader.nodeName
        let srcFD = open(srcRoot.appendingPathComponent("\(nodeName)/experts.bin").path, O_RDONLY)
        guard srcFD >= 0 else { throw XCTSkip("no source experts") }
        defer { close(srcFD) }
        let varNode = home.appending(path: "Downloads/TTDD/models/\(V3VariantRuntime.artifactRootName)/\(nodeName)")
        let expFD = open(varNode.appendingPathComponent("experts_v3.bin").path, O_RDONLY)
        guard expFD >= 0 else { throw XCTSkip("no variant experts") }
        defer { close(expFD) }
        let cbData = try Data(contentsOf: varNode.appendingPathComponent("codebooks4d_v3.bin"))
        let variant = V3VariantRuntime.variant
        var recBuf = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        var sliceBuf = [UInt8](repeating: 0, count: variant.sliceBytes)
        var cosAll: [Double] = []
        for ord in [0, 7, 14, 27] {
            let blk = geom.moeBlockIndices[ord]
            guard let eb = geom.routedExpertBlocksByBlock[blk] else { continue }
            let cbStart = ord * variant.codebookLayerBytes
            let cbSlice = cbData.subdata(in: cbStart..<(cbStart + variant.codebookLayerBytes))
            var cb = [UInt16](repeating: 0, count: variant.centroidCount * 4)
            cbSlice.withUnsafeBytes { raw in
                let p = raw.bindMemory(to: UInt16.self)
                for i in 0..<cb.count { cb[i] = UInt16(littleEndian: p[i]) }
            }
            for e in [0, 17, 250, 511] {
                let srcOff = eb.offset + UInt64(e * V2Constants.mxfp4SliceBytes)
                _ = recBuf.withUnsafeMutableBytes { raw in pread(srcFD, raw.baseAddress, V2Constants.mxfp4SliceBytes, off_t(srcOff)) }
                let varOff = UInt64(ord * 512 + e) * UInt64(variant.sliceBytes)
                _ = sliceBuf.withUnsafeMutableBytes { raw in pread(expFD, raw.baseAddress, variant.sliceBytes, off_t(varOff)) }
                let trueW = try Mistral5NanoMXFP4.decodeRecord(Data(recBuf))
                let got = try sliceBuf.withUnsafeBufferPointer { sb in
                    try cb.withUnsafeBufferPointer { cbuf in
                        try Hobbit2D32Codec.decodeReference(slice: sb, codebookFP16: cbuf, verifyCRC: true, variant: variant)
                    }
                }
                var dot = 0.0, na = 0.0, nb = 0.0
                for i in 0..<trueW.w1.count {
                    let a = Double(trueW.w1[i]), b = Double(got.w1[i])
                    dot += a * b; na += a * a; nb += b * b
                }
                for i in 0..<trueW.w2.count {
                    let a = Double(trueW.w2[i]), b = Double(got.w2[i])
                    dot += a * b; na += a * a; nb += b * b
                }
                let cos = dot / (na.squareRoot() * nb.squareRoot())
                cosAll.append(cos)
            }
        }
        let mean = cosAll.reduce(0, +) / Double(max(1, cosAll.count))
        let minCos = cosAll.min() ?? 0
        print("V3-VARIANT-REAL-COS \(V3VariantRuntime.name) mean=\(mean) min=\(minCos) samples=\(cosAll.count)")
        XCTAssertGreaterThan(mean, 0.97)
    }
    func testExactMXFP4ModeCapacityAndSource() throws {
        guard V3ExactMXFP4Runtime.enabled else {
            throw XCTSkip("exact MXFP4 mode is opt-out (TTDD_V3_ALL_MXFP4=0 or TTDD_V3_HOBBIT_VARIANT=D|G|E); set TTDD_V3_ALL_MXFP4=1 to exercise the exact MXFP4 arena")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        // Exact-mode default leaves the adaptive Tier-1 pool unseeded (0/layer);
        // exercise the seeding I/O path with 1 seed/layer via the runtime override.
        setenv("TTDD_V3_EXACT_SEEDS_PER_LAYER", "1", 1)
        defer { unsetenv("TTDD_V3_EXACT_SEEDS_PER_LAYER") }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let loaded = try V2ArtifactLoader.loadNode(
            device: device,
            v2RootDirectory: v2Root,
            rank: 0,
            options: V2ArtifactLoader.Options(
                verifyDigests: false,
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: false
            )
        )
        let profile = V2MemoryArena.ArenaProfile.baseline4032
        print("V3-EXACT-MXFP4 t1=\(profile.adaptiveTier1HobbitSlots) t2=\(profile.tier2PosixExpertSlots) expBytes=\(profile.expertArenaBytes) mtpOff=\(loaded.arena.pinnedMTPHobbitBufferOffset) source=\(loaded.expertsTailURL.path) cacheFmt=\(loaded.expertCache.targetFormat)")
        let expectedAdaptiveT1 = V2MemoryArena.v3AllHobbitAdaptiveTier1Slots
            + (V2MemoryArena.v3ExactBorrowMTPSlots ? V2MemoryArena.v3MTPBorrowSlotCount : 0)
        XCTAssertEqual(profile.adaptiveTier1HobbitSlots, expectedAdaptiveT1)
        XCTAssertEqual(profile.tier2PosixExpertSlots, 800)
        XCTAssertEqual(loaded.expertCache.targetFormat, .mxfp4)
        XCTAssertFalse(
            loaded.arena.mtpExpertsLoaded,
            "MTP experts (285 MiB) must load lazily on first Tree-MTP use, not during arena init"
        )
        XCTAssertTrue(loaded.expertsTailURL.path.contains("mistral5nano-fast/node1/experts.bin"))
        let seeds = V2MemoryArena.allHobbitSeedEntries(from: loaded.manifest.hotExpertSlots)
        XCTAssertEqual(seeds.count, V2Constants.moeBlockCount)
        let first = seeds[0]
        let key = first.moeOrdinal * 512 + Int(first.expertID)
        let srcFD = open(loaded.expertsTailURL.path, O_RDONLY)
        XCTAssertGreaterThanOrEqual(srcFD, 0)
        defer { close(srcFD) }
        var srcBuf = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        _ = srcBuf.withUnsafeMutableBytes { raw in
            pread(srcFD, raw.baseAddress, V2Constants.mxfp4SliceBytes, off_t(UInt64(key) * UInt64(V2Constants.mxfp4SliceBytes)))
        }
        let dstPtr = loaded.arena.expertArenaBuffer.contents()
            .advanced(by: V2MemoryArena.adaptiveTier1Offset)
        let dstData = Data(bytes: dstPtr, count: V2Constants.mxfp4SliceBytes)
        XCTAssertEqual(dstData, Data(srcBuf), "first seeded adaptive T1 exact MXFP4 slice must match source record")
    }

    func testExactMXFP4LazyMTPReloadMatchesFile() throws {
        guard V3ExactMXFP4Runtime.enabled else {
            throw XCTSkip("exact MXFP4 mode is opt-out; set TTDD_V3_ALL_MXFP4=1 to exercise exact MXFP4")
        }
        guard let device = MTLCreateSystemDefaultDevice() else { throw XCTSkip("Metal unavailable") }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let loaded = try V2ArtifactLoader.loadNode(
            device: device,
            v2RootDirectory: v2Root,
            rank: 0,
            options: V2ArtifactLoader.Options(
                verifyDigests: false,
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: false
            )
        )
        XCTAssertFalse(loaded.arena.mtpExpertsLoaded)
        try loaded.arena.reloadPinnedMTPExperts(nodeDirectory: loaded.nodeDirectory)
        XCTAssertTrue(loaded.arena.mtpExpertsLoaded)
        let mtpURL = loaded.nodeDirectory.appendingPathComponent("mtp_experts_v2.bin")
        let expected = V2Constants.pinnedMTPHobbitSlots * V2Constants.hobbitDSliceBytes
        let mapped = try Data(contentsOf: mtpURL, options: .alwaysMapped)
        XCTAssertEqual(mapped.count, expected)
        let dst = loaded.arena.expertArenaBuffer.contents()
            .advanced(by: loaded.arena.pinnedMTPHobbitBufferOffset)
        let diff: Int32 = mapped.withUnsafeBytes { raw in
            memcmp(dst, raw.baseAddress!, expected)
        }
        XCTAssertEqual(diff, 0, "lazy MTP reload must restore every byte from mtp_experts_v2.bin")
    }
}
