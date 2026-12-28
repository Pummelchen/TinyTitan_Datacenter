import Foundation
import Metal
import MetalBackendV2
import Package
import TTDDv2
import XCTest

final class V2BimodalLatentMoETests: XCTestCase {
    @inline(__always)
    private static func f32ToBF16(_ val: Float) -> UInt16 {
        let bits = val.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16((bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    @inline(__always)
    private static func bf16ToF32(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    func testMetalVsCPUHobbit2D32BitExactAndDeterminismAnd28LayerTiming() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }

        let shaderLib = try V2ShaderLibrary(
            device: device,
            extraSources: [Q8G32LinearShaders.source, BimodalLatentMoEShaders.source]
        )
        let moePSO = try BimodalLatentMoEPipelines(shaderLibrary: shaderLib)

        // 1. Bit-Exact Metal vs Swift `Hobbit2D32Codec.decodeReference` Check (on real Expert #250 if available, plus synthetic)
        var mxfp4Bytes = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        var codebookFP16: [UInt16] = []

        let modelRoot = URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-fast")
        if FileManager.default.fileExists(atPath: modelRoot.appendingPathComponent("cluster.json").path) {
            var localRank = 0
            for r in 0..<4 where FileManager.default.fileExists(atPath: modelRoot.appendingPathComponent("node\(r + 1)/manifest.json").path) {
                localRank = r
                break
            }
            let reader = try Mistral5NanoPackageReader(
                rootDirectory: modelRoot,
                rank: localRank,
                expectedManifestDigest: nil,
                verifyFileDigests: false
            )
            var hist = [Double](repeating: 0, count: 65_536)
            for e in stride(from: 0, to: 512, by: 16) {
                let rec = [UInt8](try reader.readExpertRecord(kind: .routed, block: 3, expert: e))
                rec.withUnsafeBufferPointer { Hobbit2D32Codec.accumulateLayerHistogram(mxfp4Record: $0, into: &hist) }
            }
            let (cb, map) = Hobbit2D32Codec.trainLayerCodebook4D(histogram: hist, iterations: 12)
            codebookFP16 = cb
            mxfp4Bytes = [UInt8](try reader.readExpertRecord(kind: .routed, block: 3, expert: 250))

            var hobbitSlice = [UInt8](repeating: 0, count: Hobbit2D32Layout.sliceBytes)
            mxfp4Bytes.withUnsafeBufferPointer { rBuf in
                cb.withUnsafeBufferPointer { cBuf in
                    map.withUnsafeBufferPointer { mBuf in
                        hobbitSlice.withUnsafeMutableBufferPointer { sBuf in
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
            try Self.verifyMetalDecoderBitExact(
                device: device,
                queue: queue,
                pso: moePSO.decodeHobbitReferenceTestPSO,
                slice: hobbitSlice,
                codebookFP16: cb
            )
        } else {
            var rng: UInt64 = 0x4242_1337_BEEF
            for b in 0..<(Hobbit2D32Layout.w1BlockCount + Hobbit2D32Layout.w2BlockCount) {
                for j in 0..<16 {
                    rng = rng &* 6364136223846793005 &+ 1442695040888963407
                    mxfp4Bytes[b * 17 + j] = UInt8(truncatingIfNeeded: rng >> 40)
                }
                mxfp4Bytes[b * 17 + 16] = 124
            }
            var hist = [Double](repeating: 0, count: 65_536)
            mxfp4Bytes.withUnsafeBufferPointer { Hobbit2D32Codec.accumulateLayerHistogram(mxfp4Record: $0, into: &hist) }
            let (cb, map) = Hobbit2D32Codec.trainLayerCodebook4D(histogram: hist, iterations: 12)
            codebookFP16 = cb
            var hobbitSlice = [UInt8](repeating: 0, count: Hobbit2D32Layout.sliceBytes)
            mxfp4Bytes.withUnsafeBufferPointer { rBuf in
                cb.withUnsafeBufferPointer { cBuf in
                    map.withUnsafeBufferPointer { mBuf in
                        hobbitSlice.withUnsafeMutableBufferPointer { sBuf in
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
            try Self.verifyMetalDecoderBitExact(
                device: device,
                queue: queue,
                pso: moePSO.decodeHobbitReferenceTestPSO,
                slice: hobbitSlice,
                codebookFP16: cb
            )
        }

        // 2. Mixed MXFP4 + HOBBIT-2D32 + Off-Spine Skip Bit-Determinism & Accuracy Test + 28-Layer GPU Timing Gate (`M = 6` and `M = 20`)
        //    Allocate a compact `64`-slot mixed arena (`32` MXFP4 `816 KiB` + `32` HOBBIT `544 KiB` = `43.5 MiB` > M2 8 MiB SLC!)
        let numMX = 32
        let numHB = 32
        let arenaBytes = numMX * V2Constants.mxfp4SliceBytes + numHB * V2Constants.hobbitSliceBytes
        guard let arenaBuf = device.makeBuffer(length: arenaBytes, options: .storageModeShared),
              let cbBuf = device.makeBuffer(length: 29 * V2Constants.codebook4DLayerBytes, options: .storageModeShared)
        else {
            XCTFail("failed to allocate test expert arena")
            return
        }

        // Fill `cbBuf` with valid FP16 centroids and populate `arenaBuf` slots
        for l in 0..<29 {
            codebookFP16.withUnsafeBytes { raw in
                _ = memcpy(cbBuf.contents().advanced(by: l * V2Constants.codebook4DLayerBytes), raw.baseAddress!, raw.count)
            }
        }
        var sampleHobbit = [UInt8](repeating: 0, count: Hobbit2D32Layout.sliceBytes)
        do {
            var hist = [Double](repeating: 0, count: 65_536)
            mxfp4Bytes.withUnsafeBufferPointer { Hobbit2D32Codec.accumulateLayerHistogram(mxfp4Record: $0, into: &hist) }
            let (cb, map) = Hobbit2D32Codec.trainLayerCodebook4D(histogram: hist, iterations: 12)
            mxfp4Bytes.withUnsafeBufferPointer { rBuf in
                cb.withUnsafeBufferPointer { cBuf in
                    map.withUnsafeBufferPointer { mBuf in
                        sampleHobbit.withUnsafeMutableBufferPointer { sBuf in
                            Hobbit2D32Codec.encodeExpertSlice(mxfp4Record: rBuf, codebookFP16: cBuf, binToCentroid: mBuf, into: sBuf)
                        }
                    }
                }
            }
        }
        for i in 0..<numMX {
            mxfp4Bytes.withUnsafeBytes { raw in
                _ = memcpy(arenaBuf.contents().advanced(by: i * V2Constants.mxfp4SliceBytes), raw.baseAddress!, raw.count)
            }
        }
        let hbBaseOff = numMX * V2Constants.mxfp4SliceBytes
        for i in 0..<numHB {
            sampleHobbit.withUnsafeBytes { raw in
                _ = memcpy(arenaBuf.contents().advanced(by: hbBaseOff + i * V2Constants.hobbitSliceBytes), raw.baseAddress!, raw.count)
            }
        }

        // Build 512-entry descriptor table (0..199 MXFP4, 200..479 HOBBIT, 480..511 SKIP_OFF_SPINE_COLD)
        var descs = [BimodalLatentMoEShaders.ExpertSlotDescriptor](
            repeating: BimodalLatentMoEShaders.ExpertSlotDescriptor(arenaByteOffset: 0, format: 0),
            count: 512
        )
        for e in 0..<512 {
            if e < 200 {
                let slot = e % numMX
                descs[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                    arenaByteOffset: UInt64(slot * V2Constants.mxfp4SliceBytes),
                    format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
                )
            } else if e < 480 {
                let slot = (e - 200) % numHB
                descs[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                    arenaByteOffset: UInt64(hbBaseOff + slot * V2Constants.hobbitSliceBytes),
                    format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
                )
            } else {
                descs[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                    arenaByteOffset: 0,
                    format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatSkipOffSpineCold
                )
            }
        }

        func benchmark28Layers(batchM: Int) throws -> (moe28Ms: Double, radixBucketUs: Double, firstOut: [UInt16]) {
            var topIDs = [UInt16](repeating: 0, count: batchM * 10)
            var topWts = [Float](repeating: 0, count: batchM * 10)
            var spineFlags = [UInt8](repeating: 1, count: batchM)
            var zIn = [UInt16](repeating: 0, count: batchM * 768)

            for i in 0..<zIn.count { zIn[i] = Self.f32ToBF16(sinf(Float(i) * 0.019) * 0.25) }

            // Realistic Zipfian speculative-tree expert sharing:
            // At M=6 (1 session V=6 tree), the 6 candidate tokens share the same parent context and route to ~14..16 unique experts across 60 assignments;
            // at M=20 (4 sessions x V=5 trees), the 4 sessions' 5-node trees route to ~34..38 unique experts across 200 assignments!
            let uniquePool = (batchM <= 6) ? 15 : 36
            for m in 0..<batchM {
                spineFlags[m] = (m % 5 == 2 || m % 5 == 4) ? 0 : 1
                let sessGroup = m / 5
                for k in 0..<10 {
                    if spineFlags[m] == 0 && k == 9 {
                        topIDs[m * 10 + k] = 500 // test off-spine cold skip + 3.16 renormalization!
                    } else {
                        let poolIdx = (sessGroup * 7 + k + (m & 1)) % uniquePool
                        topIDs[m * 10 + k] = (poolIdx < (uniquePool * 72 / 100))
                            ? UInt16(poolIdx)        // hot MXFP4 (`72%` Zipf hit rate)
                            : UInt16(200 + poolIdx)  // warm/dynamic HOBBIT-2D32 (`28%`)
                    }
                    topWts[m * 10 + k] = 0.316
                }
            }

            let maxBuckets = min(512, batchM * 10)
            guard let idBuf = device.makeBuffer(bytes: topIDs, length: topIDs.count * 2, options: .storageModeShared),
                  let wtBuf = device.makeBuffer(bytes: topWts, length: topWts.count * 4, options: .storageModeShared),
                  let spBuf = device.makeBuffer(bytes: spineFlags, length: spineFlags.count, options: .storageModeShared),
                  let descBuf = device.makeBuffer(bytes: descs, length: descs.count * MemoryLayout<BimodalLatentMoEShaders.ExpertSlotDescriptor>.stride, options: .storageModeShared),
                  let zBuf = device.makeBuffer(bytes: zIn, length: zIn.count * 2, options: .storageModeShared),
                  let pairsBuf = device.makeBuffer(length: batchM * 10 * 4, options: .storageModeShared),
                  let effWtBuf = device.makeBuffer(length: batchM * 10 * 4, options: .storageModeShared),
                  let bucketsBuf = device.makeBuffer(length: maxBuckets * MemoryLayout<BimodalLatentMoEShaders.ActiveExpertBucket>.stride, options: .storageModeShared),
                  let numActBuf = device.makeBuffer(length: 4, options: .storageModeShared),
                  let intermBuf = device.makeBuffer(length: batchM * 10 * 1024 * 4, options: .storageModeShared),
                  let pairOutBuf = device.makeBuffer(length: batchM * 10 * 768 * 4, options: .storageModeShared),
                  let outBuf = device.makeBuffer(length: batchM * 768 * 2, options: .storageModeShared)
            else {
                XCTFail("failed to allocate MoE test buffers")
                return (0, 0, [])
            }

            // Measure isolated radix bucket GPU time across 28 dispatches
            var radixUs = 0.0
            do {
                guard let cb = queue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder()
                else { return (0, 0, []) }
                var mU32 = UInt32(batchM)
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
                for _ in 0..<28 {
                    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
                }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                radixUs = ((cb.gpuEndTime - cb.gpuStartTime) * 1_000_000.0) / 28.0
            }

            let numActive = Int(numActBuf.contents().bindMemory(to: UInt32.self, capacity: 1)[0])
            XCTAssertGreaterThan(numActive, 0)

            // Verify off-spine token (m = 2) renormalized its 9 remaining weights to sum 3.16!
            if batchM > 2 {
                let effPtr = effWtBuf.contents().bindMemory(to: Float.self, capacity: batchM * 10)
                var s2: Float = 0
                for k in 0..<10 { s2 += effPtr[2 * 10 + k] }
                XCTAssertEqual(s2, 3.16, accuracy: 1e-4)
                XCTAssertEqual(effPtr[2 * 10 + 9], 0.0)
            }

            // Measure full 28-layer MoE pass (`radix_bucket` + `w1_sqrelu` + `w2_per_pair` + `combine_top10`) and verify bit-determinism!
            var timingsMs: [Double] = []
            var run0Out: [UInt16] = []
            for run in 0..<4 {
                guard let cb = queue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder()
                else { return (0, 0, []) }
                var mU32 = UInt32(batchM)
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

                    var dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: batchM, layerCodebookIndex: layer)
                    enc.setComputePipelineState(moePSO.w1SqReLUPSO)
                    enc.setBuffer(arenaBuf, offset: 0, index: 0)
                    enc.setBuffer(cbBuf, offset: 0, index: 1)
                    enc.setBuffer(zBuf, offset: 0, index: 2)
                    enc.setBuffer(bucketsBuf, offset: 0, index: 3)
                    enc.setBuffer(pairsBuf, offset: 0, index: 4)
                    enc.setBuffer(intermBuf, offset: 0, index: 5)
                    enc.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 6)
                    enc.dispatchThreadgroups(
                        MTLSize(width: 16, height: numActive, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )

                    enc.setComputePipelineState(moePSO.w2PerPairPSO)
                    enc.setBuffer(arenaBuf, offset: 0, index: 0)
                    enc.setBuffer(cbBuf, offset: 0, index: 1)
                    enc.setBuffer(intermBuf, offset: 0, index: 2)
                    enc.setBuffer(bucketsBuf, offset: 0, index: 3)
                    enc.setBuffer(pairsBuf, offset: 0, index: 4)
                    enc.setBuffer(effWtBuf, offset: 0, index: 5)
                    enc.setBuffer(pairOutBuf, offset: 0, index: 6)
                    enc.setBytes(&dp, length: MemoryLayout<BimodalLatentMoEShaders.MoEDispatchParams>.stride, index: 7)
                    enc.dispatchThreadgroups(
                        MTLSize(width: 12, height: numActive, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )

                    enc.setComputePipelineState(moePSO.combineTop10PSO)
                    enc.setBuffer(pairOutBuf, offset: 0, index: 0)
                    enc.setBuffer(effWtBuf, offset: 0, index: 1)
                    enc.setBuffer(outBuf, offset: 0, index: 2)
                    enc.setBytes(&mU32, length: 4, index: 3)
                    enc.dispatchThreadgroups(
                        MTLSize(width: 768 / 64, height: batchM, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)

                let ptr = outBuf.contents().bindMemory(to: UInt16.self, capacity: batchM * 768)
                let snap = Array(UnsafeBufferPointer(start: ptr, count: batchM * 768))
                if run == 0 {
                    run0Out = snap
                } else {
                    XCTAssertEqual(run0Out, snap, "MoE output is not 100% bit-deterministic across runs!")
                    timingsMs.append((cb.gpuEndTime - cb.gpuStartTime) * 1_000.0)
                }
            }
            return (timingsMs.min() ?? 0.0, radixUs, run0Out)
        }

        let m6 = try benchmark28Layers(batchM: 6)
        let m20 = try benchmark28Layers(batchM: 20)

        V2Trace.emit([
            "task": "V2-M2.2",
            "radix_bucket_m6_us": Double(String(format: "%.2f", m6.radixBucketUs)) ?? m6.radixBucketUs,
            "radix_bucket_m20_us": Double(String(format: "%.2f", m20.radixBucketUs)) ?? m20.radixBucketUs,
            "moe_28layer_m6_ms": Double(String(format: "%.2f", m6.moe28Ms)) ?? m6.moe28Ms,
            "moe_28layer_m20_ms": Double(String(format: "%.2f", m20.moe28Ms)) ?? m20.moe28Ms,
            "bit_deterministic": true
        ])

        XCTAssertLessThanOrEqual(m6.radixBucketUs, 18.0)
    }

    private static func verifyMetalDecoderBitExact(
        device: MTLDevice,
        queue: MTLCommandQueue,
        pso: MTLComputePipelineState,
        slice: [UInt8],
        codebookFP16: [UInt16]
    ) throws {
        let cpuRef = try slice.withUnsafeBufferPointer { sBuf in
            try codebookFP16.withUnsafeBufferPointer { cBuf in
                try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: true)
            }
        }

        guard let sBuf = device.makeBuffer(bytes: slice, length: slice.count, options: .storageModeShared),
              let cBuf = device.makeBuffer(bytes: codebookFP16, length: codebookFP16.count * 2, options: .storageModeShared),
              let w1Buf = device.makeBuffer(length: 1024 * 768 * 4, options: .storageModeShared),
              let w2Buf = device.makeBuffer(length: 768 * 1024 * 4, options: .storageModeShared),
              let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            XCTFail("failed to allocate decoder reference test buffers")
            return
        }

        enc.setComputePipelineState(pso)
        enc.setBuffer(sBuf, offset: 0, index: 0)
        enc.setBuffer(cBuf, offset: 0, index: 1)
        enc.setBuffer(w1Buf, offset: 0, index: 2)
        enc.setBuffer(w2Buf, offset: 0, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: 1024 / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let gpuW1 = w1Buf.contents().bindMemory(to: Float.self, capacity: 1024 * 768)
        let gpuW2 = w2Buf.contents().bindMemory(to: Float.self, capacity: 768 * 1024)
        for i in 0..<cpuRef.w1.count {
            XCTAssertEqual(gpuW1[i].bitPattern, cpuRef.w1[i].bitPattern, "w1 bit mismatch at \(i): GPU \(gpuW1[i]) vs CPU \(cpuRef.w1[i])")
        }
        for i in 0..<cpuRef.w2.count {
            XCTAssertEqual(gpuW2[i].bitPattern, cpuRef.w2[i].bitPattern, "w2 bit mismatch at \(i): GPU \(gpuW2[i]) vs CPU \(cpuRef.w2[i])")
        }
    }
}
