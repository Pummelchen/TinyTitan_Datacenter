import Darwin
import Foundation
import Metal
import MetalBackendV2
import TTDDv3
import XCTest

final class V3KernelBandwidthLeverParityTests: XCTestCase {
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

    private func withEnvFlag(_ name: String, value: String?, _ body: () throws -> Void) rethrows {
        let prev = Darwin.getenv(name).map { String(cString: $0) }
        if let value {
            _ = Darwin.setenv(name, value, 1)
        } else {
            _ = Darwin.unsetenv(name)
        }
        defer {
            if let prev {
                _ = Darwin.setenv(name, prev, 1)
            } else {
                _ = Darwin.unsetenv(name)
            }
        }
        try body()
    }

    func testZeroAllocDarwinGetenvToggles() {
        withEnvFlag("TTDD_V3_BW_LEVER1", value: nil) {
            XCTAssertTrue(V2MacroBlockExecutor.isBandwidthLever1Enabled())
        }
        withEnvFlag("TTDD_V3_BW_LEVER1", value: "0") {
            XCTAssertFalse(V2MacroBlockExecutor.isBandwidthLever1Enabled())
        }
        withEnvFlag("TTDD_V3_BW_LEVER1", value: "1") {
            XCTAssertTrue(V2MacroBlockExecutor.isBandwidthLever1Enabled())
        }
    }

    /// `TTDD_V3_BW_LEVER1`: Verifies bit-exact (`0`-ULP BF16 / tagged publish word) parity across
    /// a 40-block `V2MacroBlockExecutor` pass + `gdp_k0_v1_colhalf_fused_prep_bf16 -> norm_epilogue`
    /// with vs without explicit intra-encoder `encoder.memoryBarrier(scope: .buffers)`.
    func testLever1IntraEncoderBarrierEliminationBitExactParity() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              device.makeSharedEvent() != nil
        else {
            throw XCTSkip("Metal device or MTLSharedEvent unavailable")
        }

        let executor = try V2MacroBlockExecutor(device: device)
        let auxSource = """
        kernel void v3_test_publish_ring(
            device const ushort* src [[buffer(0)]],
            device atomic_uint*  dst [[buffer(1)]],
            constant uint& wordCount [[buffer(2)]],
            constant uint& tag       [[buffer(3)]],
            uint tid [[thread_index_in_threadgroup]]
        ) {
            for (uint i = tid; i < wordCount; i += 128u) {
                const uint v = uint(src[i]);
                atomic_store_explicit(&dst[i], tag | v, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_device);
            if (tid == 0u) {
                atomic_store_explicit(&dst[32768u], tag, memory_order_relaxed);
            }
        }
        """
        let auxLib = try V2ShaderLibrary(device: device, extraSources: [auxSource])
        guard let pubFn = auxLib.library.makeFunction(name: "v3_test_publish_ring") else {
            XCTFail("missing v3_test_publish_ring")
            return
        }
        let publishPSO = try device.makeComputePipelineState(function: pubFn)

        for batchM in [1, 2, 4] {
            let slotUshorts = 32 * 61_824
            var rng: UInt64 = 0x9E37_79B9_7F4A_7C15 ^ UInt64(batchM)
            func nextBF16(_ scale: Float = 0.35) -> UInt16 {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                let v = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * scale
                return Self.f32ToBF16(v)
            }

            var initPool = [UInt16](repeating: 0, count: batchM * slotUshorts)
            for s in 0..<batchM {
                for i in 0..<(6 * 128 * 64) {
                    initPool[s * slotUshorts + i] = nextBF16(0.20)
                }
            }
            var treeSpecs: [TreeGDPAndSparseMQAShaders.TreeNodeSpec] = []
            for s in 0..<batchM {
                treeSpecs.append(.init(
                    parentNode: -1, anc1: -1, anc2: -2, anc3: -3,
                    dstGDPSlot: Int32(s), srcGDPSlot: Int32(s)
                ))
            }
            let qConv = (0..<(batchM * 768)).map { _ in nextBF16(0.4) }
            let kConv = (0..<(batchM * 2_304)).map { _ in nextBF16(0.4) }
            let vConv = (0..<(batchM * 1_152)).map { _ in nextBF16(0.4) }
            let dLog  = (0..<(batchM * 6)).map { _ in nextBF16(0.5) }
            let bLog  = (0..<(batchM * 18)).map { _ in nextBF16(0.7) }
            let aLog  = (0..<6).map { h in Self.f32ToBF16(-1.1 + Float(h) * 0.12) }
            let dtB   = (0..<6).map { _ in Self.f32ToBF16(0.25) }
            let wGate = (0..<(batchM * 384)).map { _ in nextBF16(0.6) }
            let oNorm = (0..<384).map { i in Self.f32ToBF16(0.85 + Float(i % 9) * 0.02) }
            let initStreams = (0..<(batchM * 3 * 3_072)).map { _ in nextBF16(0.3) }
            let logits3 = (0..<6).map { _ in nextBF16(0.2) }
            let norm3K  = (0..<3_072).map { _ in nextBF16(0.9) }

            func runPass(lever1On: Bool) throws -> (gated: [UInt16], ring: [UInt16], published: [UInt32]) {
                var resultGated: [UInt16] = []
                var resultRing: [UInt16] = []
                var resultPub: [UInt32] = []
                try withEnvFlag("TTDD_V3_BW_LEVER1", value: lever1On ? "1" : "0") {
                    let poolBuf = device.makeBuffer(bytes: initPool, length: initPool.count * 2, options: .storageModeShared)!
                    let specsBuf = device.makeBuffer(bytes: treeSpecs, length: treeSpecs.count * MemoryLayout<TreeGDPAndSparseMQAShaders.TreeNodeSpec>.stride, options: .storageModeShared)!
                    let qBuf = device.makeBuffer(bytes: qConv, length: qConv.count * 2, options: .storageModeShared)!
                    let kBuf = device.makeBuffer(bytes: kConv, length: kConv.count * 2, options: .storageModeShared)!
                    let vBuf = device.makeBuffer(bytes: vConv, length: vConv.count * 2, options: .storageModeShared)!
                    let dBuf = device.makeBuffer(bytes: dLog, length: dLog.count * 2, options: .storageModeShared)!
                    let bBuf = device.makeBuffer(bytes: bLog, length: bLog.count * 2, options: .storageModeShared)!
                    let aBuf = device.makeBuffer(bytes: aLog, length: aLog.count * 2, options: .storageModeShared)!
                    let dtBuf = device.makeBuffer(bytes: dtB, length: dtB.count * 2, options: .storageModeShared)!
                    let wgBuf = device.makeBuffer(bytes: wGate, length: wGate.count * 2, options: .storageModeShared)!
                    let onBuf = device.makeBuffer(bytes: oNorm, length: oNorm.count * 2, options: .storageModeShared)!
                    let gateF32Buf = device.makeBuffer(length: batchM * 384 * 4, options: .storageModeShared)!
                    let gatedOutBuf = device.makeBuffer(length: batchM * 384 * 2, options: .storageModeShared)!
                    let streamsBuf = device.makeBuffer(bytes: initStreams, length: initStreams.count * 2, options: .storageModeShared)!
                    let logitsBuf = device.makeBuffer(bytes: logits3, length: logits3.count * 2, options: .storageModeShared)!
                    let normBuf = device.makeBuffer(bytes: norm3K, length: norm3K.count * 2, options: .storageModeShared)!
                    let ringBuf = device.makeBuffer(length: batchM * 3_840 * 2, options: .storageModeShared)!
                    let pubBuf = device.makeBuffer(length: 32_769 * 4, options: .storageModeShared)!
                    memset(gateF32Buf.contents(), 0, gateF32Buf.length)
                    memset(gatedOutBuf.contents(), 0, gatedOutBuf.length)
                    memset(ringBuf.contents(), 0, ringBuf.length)
                    memset(pubBuf.contents(), 0, pubBuf.length)

                    // 1. Test K=0 V=1 GDP rollout -> norm epilogue intra-encoder barrier toggle.
                    do {
                        let cb = queue.makeCommandBuffer()!
                        let enc = cb.makeComputeCommandEncoder()!
                        var rp = TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams(
                            sessionsS: batchM, treeWidthV: 1, gdpBlockOrdinal: 0, secondCheckpointNode: -1
                        )
                        enc.setComputePipelineState(executor.attnPipelines.gdpK0V1FusedPrepPSO)
                        enc.setBuffer(poolBuf, offset: 0, index: 0)
                        enc.setBuffer(specsBuf, offset: 0, index: 1)
                        enc.setBuffer(qBuf, offset: 0, index: 2)
                        enc.setBuffer(kBuf, offset: 0, index: 3)
                        enc.setBuffer(dBuf, offset: 0, index: 4)
                        enc.setBuffer(bBuf, offset: 0, index: 5)
                        enc.setBuffer(aBuf, offset: 0, index: 6)
                        enc.setBuffer(dtBuf, offset: 0, index: 7)
                        enc.setBuffer(vBuf, offset: 0, index: 8)
                        enc.setBuffer(wgBuf, offset: 0, index: 9)
                        enc.setBuffer(onBuf, offset: 0, index: 10)
                        enc.setBuffer(gatedOutBuf, offset: 0, index: 11)
                        enc.setBuffer(gateF32Buf, offset: 0, index: 12)
                        enc.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 13)
                        enc.dispatchThreadgroups(
                            MTLSize(width: 12, height: batchM, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                        )
                        if !V2MacroBlockExecutor.isBandwidthLever1Enabled() {
                            enc.memoryBarrier(scope: .buffers)
                        }
                        enc.setComputePipelineState(executor.attnPipelines.gdpK0V1NormEpiloguePSO)
                        enc.setBuffer(gateF32Buf, offset: 0, index: 0)
                        enc.setBuffer(onBuf, offset: 0, index: 1)
                        enc.setBuffer(gatedOutBuf, offset: 0, index: 2)
                        enc.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 3)
                        enc.dispatchThreadgroups(
                            MTLSize(width: 6, height: batchM, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                        )
                        enc.endEncoding()
                        cb.commit()
                        cb.waitUntilCompleted()
                        XCTAssertEqual(cb.status, .completed)
                    }

                    // 2. Test full 40-block executor with intra-encoder ring publish kernel.
                    // Create fresh MTLSharedEvent instances per pass because MTLSharedEvent.signaledValue is monotonic!
                    let localRingEvent = try XCTUnwrap(device.makeSharedEvent())
                    let localSlotEvent = try XCTUnwrap(device.makeSharedEvent())
                    localRingEvent.signaledValue = 99
                    localSlotEvent.signaledValue = 199
                    func encodeStage(_ enc: MTLComputeCommandEncoder, _ m: Int) {
                        var tok = UInt32(m)
                        var eps: Float = 1e-5
                        enc.setComputePipelineState(executor.wideReadPSO)
                        enc.setBuffer(streamsBuf, offset: 0, index: 0)
                        enc.setBuffer(logitsBuf, offset: 0, index: 1)
                        enc.setBuffer(normBuf, offset: 0, index: 2)
                        enc.setBuffer(ringBuf, offset: 0, index: 3)
                        enc.setBytes(&tok, length: 4, index: 4)
                        enc.setBytes(&eps, length: 4, index: 5)
                        enc.dispatchThreadgroups(
                            MTLSize(width: m, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                        )
                        var maxF: Float = 0.1
                        enc.setComputePipelineState(executor.wideWriteInPlacePSO)
                        enc.setBuffer(streamsBuf, offset: 0, index: 0)
                        enc.setBuffer(ringBuf, offset: 0, index: 1)
                        enc.setBuffer(logitsBuf, offset: 0, index: 2)
                        enc.setBuffer(logitsBuf, offset: 6, index: 3)
                        enc.setBytes(&tok, length: 4, index: 4)
                        enc.setBytes(&maxF, length: 4, index: 5)
                        let total = m * 3_072
                        enc.dispatchThreadgroups(
                            MTLSize(width: (total + 127) / 128, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                        )
                    }
                    let callbacks = V2MacroBlockExecutor.BlockComputeCallbacks(
                        encodeAttention: { _, enc, m in encodeStage(enc, m) },
                        encodeDenseFFN: { _, enc, m in encodeStage(enc, m) },
                        encodeMoEShortcutAndGate: { _, enc, m in encodeStage(enc, m) },
                        encodeMoERoutedExperts: { _, enc, m in encodeStage(enc, m) },
                        encodeMoESharedAndShardedUp: { _, enc, m in encodeStage(enc, m) },
                        encodeFinalReadoutAndLMHead: { enc, m in encodeStage(enc, m) },
                        encodeRingReadyPublish: { enc, srcByteOff, elemCount, seq in
                            var words = UInt32(elemCount)
                            var tag = (UInt32(truncatingIfNeeded: seq) & 0xFFFF) << 16
                            enc.setComputePipelineState(publishPSO)
                            enc.setBuffer(ringBuf, offset: srcByteOff, index: 0)
                            enc.setBuffer(pubBuf, offset: 0, index: 1)
                            enc.setBytes(&words, length: 4, index: 2)
                            enc.setBytes(&tag, length: 4, index: 3)
                            enc.dispatchThreadgroups(
                                MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                            )
                        },
                        encodeMoESharedW1W2: { _, enc, m in encodeStage(enc, m) },
                        encodeMoERoutedUpAdd: { _, enc, m in encodeStage(enc, m) },
                        splitMoESync: true,
                        cpuShortcut: true
                    )
                    let plan = try executor.encodeForwardPass40Blocks(
                        queue: queue,
                        ringEvent: localRingEvent,
                        slotEvent: localSlotEvent,
                        initialRingSeq: 100,
                        initialSlotSeq: 200,
                        batchM: batchM,
                        commitImmediately: false,
                        ringSync: true,
                        slotSync: false,
                        callbacks: callbacks
                    )
                    // Pre-acknowledge mocked ring waits so all 100 publish stages run end-to-end on GPU.
                    localRingEvent.signaledValue = plan.nextRingSequence &- 1
                    for cb in plan.macroCommandBuffers { cb.commit() }
                    plan.macroCommandBuffers.last?.waitUntilCompleted()
                    for cb in plan.macroCommandBuffers {
                        XCTAssertEqual(cb.status, .completed)
                    }

                    let gPtr = gatedOutBuf.contents().assumingMemoryBound(to: UInt16.self)
                    resultGated = Array(UnsafeBufferPointer(start: gPtr, count: batchM * 384))
                    let rPtr = ringBuf.contents().assumingMemoryBound(to: UInt16.self)
                    resultRing = Array(UnsafeBufferPointer(start: rPtr, count: batchM * 3_072))
                    let pPtr = pubBuf.contents().assumingMemoryBound(to: UInt32.self)
                    resultPub = Array(UnsafeBufferPointer(start: pPtr, count: batchM * 3_072))
                }
                return (resultGated, resultRing, resultPub)
            }

            let base = try runPass(lever1On: false)
            let fast = try runPass(lever1On: true)

            for v in fast.gated {
                XCTAssertTrue(Self.bf16ToF32(v).isFinite, "NaN/Inf in Lever 1 gated output")
            }
            for v in fast.ring {
                XCTAssertTrue(Self.bf16ToF32(v).isFinite, "NaN/Inf in Lever 1 ring output")
            }
            XCTAssertEqual(base.gated, fast.gated, "0-ULP BF16 mismatch in Lever 1 GDP rollout->epilogue (M=\(batchM))")
            XCTAssertEqual(base.ring, fast.ring, "0-ULP BF16 mismatch in Lever 1 40-block ring buffer (M=\(batchM))")
            XCTAssertEqual(base.published, fast.published, "0-ULP tagged word mismatch in Lever 1 ring publish (M=\(batchM))")
        }
    }

    /// `V3-IDEA-78` (`V3-BUG-GPU-PROF`): Verifies `canUseDispatchBoundaryGPUCounterSampling(device:)`
    /// checks `device.supportsCounterSampling(.atDispatchBoundary)` (which is `false` on Apple M2 `AGXG14G`,
    /// preventing the `sampleCountersInBuffer` `Abort trap: 6` crash under `TTDD_V3_GPU_PROFILE=1`)
    /// and verifies `cbGPUExecutionSpanMicroseconds` returns positive hardware GPU timestamps on completed CBs.
    func testV3Idea78DispatchBoundaryCounterSamplingGuardAndCBTimestampSpan() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let expectedDispatchOK = device.supportsCounterSampling(.atDispatchBoundary)
        XCTAssertEqual(
            V2DistributedModelRunner.canUseDispatchBoundaryGPUCounterSampling(device: device),
            expectedDispatchOK
        )
        if device.name.contains("M2") {
            XCTAssertFalse(
                expectedDispatchOK,
                "Apple M2 AGXG14G does not support .atDispatchBoundary mid-encoder sampleCountersInBuffer"
            )
        }

        let executor = try V2MacroBlockExecutor(device: device)
        let bufA = try XCTUnwrap(device.makeBuffer(length: 6 * 3_072 * 2, options: .storageModeShared))
        let bufB = try XCTUnwrap(device.makeBuffer(length: 6, options: .storageModeShared))
        let bufC = try XCTUnwrap(device.makeBuffer(length: 3_072 * 2, options: .storageModeShared))
        let bufOut = try XCTUnwrap(device.makeBuffer(length: 2 * 3_072 * 2, options: .storageModeShared))
        let cb = try XCTUnwrap(queue.makeCommandBuffer())
        let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
        var tok: UInt32 = 2
        var eps: Float = 1e-5
        enc.setComputePipelineState(executor.wideReadPSO)
        enc.setBuffer(bufA, offset: 0, index: 0)
        enc.setBuffer(bufB, offset: 0, index: 1)
        enc.setBuffer(bufC, offset: 0, index: 2)
        enc.setBuffer(bufOut, offset: 0, index: 3)
        enc.setBytes(&tok, length: 4, index: 4)
        enc.setBytes(&eps, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: 2, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        let spanUs = V2DistributedModelRunner.cbGPUExecutionSpanMicroseconds([cb])
        XCTAssertGreaterThan(spanUs, 0.0, "Completed Metal CB must report positive hardware gpuEndTime - gpuStartTime span")
    }
}
