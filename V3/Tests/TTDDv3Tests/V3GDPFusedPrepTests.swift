import Foundation
import Metal
import MetalBackendV2
import TTDDv3
import XCTest

final class V3GDPFusedPrepTests: XCTestCase {
    private static func f32ToBF16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 { return UInt16((bits >> 16) | 0x0040) }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    func testFusedPrepMatchesSeparatePrepRolloutBitExact() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let shaderLib = try V2ShaderLibrary(
            device: device,
            extraSources: [TreeGDPAndSparseMQAShaders.source]
        )
        let pso = try TreeGDPAndSparseMQAPipelines(shaderLibrary: shaderLib)
        let slotUshorts = 32 * 61_824
        let poolBytes = 2 * slotUshorts * 2
        var rng: UInt32 = 0x1357_2468
        func nextU32() -> UInt32 { rng = rng &* 1_664_525 &+ 1_013_904_223; return rng }
        func randBF16(_ amp: Float = 0.5) -> UInt16 {
            Self.f32ToBF16((Float(Int(nextU32() >> 16) % 2001 - 1000) / 500.0) * amp)
        }

        var initPool = [UInt8](repeating: 0, count: poolBytes)
        for i in 0..<initPool.count { initPool[i] = UInt8(truncatingIfNeeded: nextU32()) }
        let poolOld = device.makeBuffer(bytes: initPool, length: poolBytes, options: .storageModeShared)!
        let poolNew = device.makeBuffer(bytes: initPool, length: poolBytes, options: .storageModeShared)!
        let specs = [TreeGDPAndSparseMQAShaders.TreeNodeSpec(
            parentNode: -1, anc1: -1, anc2: -2, anc3: -3, dstGDPSlot: 1, srcGDPSlot: 0
        )]
        let specsBuf = device.makeBuffer(bytes: specs, length: MemoryLayout<TreeGDPAndSparseMQAShaders.TreeNodeSpec>.stride, options: .storageModeShared)!
        var qConv = [UInt16](repeating: 0, count: 768)
        var kConv = [UInt16](repeating: 0, count: 2304)
        var decayLog = [UInt16](repeating: 0, count: 6)
        var betaLog = [UInt16](repeating: 0, count: 18)
        var aLog = [UInt16](repeating: 0, count: 6)
        var dtBias = [UInt16](repeating: 0, count: 6)
        var vConv = [UInt16](repeating: 0, count: 1152)
        var woGate = [UInt16](repeating: 0, count: 384)
        var oNorm = [UInt16](repeating: 0, count: 384)
        for i in 0..<qConv.count { qConv[i] = randBF16() }
        for i in 0..<kConv.count { kConv[i] = randBF16() }
        for i in 0..<decayLog.count { decayLog[i] = randBF16(2.0) }
        for i in 0..<betaLog.count { betaLog[i] = randBF16(2.0) }
        for i in 0..<aLog.count { aLog[i] = randBF16(1.0) }
        for i in 0..<dtBias.count { dtBias[i] = randBF16(1.0) }
        for i in 0..<vConv.count { vConv[i] = randBF16() }
        for i in 0..<woGate.count { woGate[i] = randBF16() }
        for i in 0..<oNorm.count { oNorm[i] = randBF16() }

        let qConvBuf = device.makeBuffer(bytes: qConv, length: qConv.count * 2, options: .storageModeShared)!
        let kConvBuf = device.makeBuffer(bytes: kConv, length: kConv.count * 2, options: .storageModeShared)!
        let decayLogBuf = device.makeBuffer(bytes: decayLog, length: decayLog.count * 2, options: .storageModeShared)!
        let betaLogBuf = device.makeBuffer(bytes: betaLog, length: betaLog.count * 2, options: .storageModeShared)!
        let aLogBuf = device.makeBuffer(bytes: aLog, length: aLog.count * 2, options: .storageModeShared)!
        let dtBiasBuf = device.makeBuffer(bytes: dtBias, length: dtBias.count * 2, options: .storageModeShared)!
        let vConvBuf = device.makeBuffer(bytes: vConv, length: vConv.count * 2, options: .storageModeShared)!
        let woGateBuf = device.makeBuffer(bytes: woGate, length: woGate.count * 2, options: .storageModeShared)!
        let oNormBuf = device.makeBuffer(bytes: oNorm, length: oNorm.count * 2, options: .storageModeShared)!

        let qNormBuf = device.makeBuffer(length: 768 * 4, options: .storageModeShared)!
        let kNormBuf = device.makeBuffer(length: 2304 * 4, options: .storageModeShared)!
        let decayBuf = device.makeBuffer(length: 18 * 4, options: .storageModeShared)!
        let betaBuf = device.makeBuffer(length: 18 * 4, options: .storageModeShared)!
        let gateOld = device.makeBuffer(length: 384 * 4, options: .storageModeShared)!
        let gateNew = device.makeBuffer(length: 384 * 4, options: .storageModeShared)!
        let gatedOld = device.makeBuffer(length: 384 * 2, options: .storageModeShared)!
        let gatedNew = device.makeBuffer(length: 384 * 2, options: .storageModeShared)!

        var rp = TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams(
            sessionsS: 1, treeWidthV: 1, gdpBlockOrdinal: 0, secondCheckpointNode: -1
        )
        var totalM: UInt32 = 1

        let cbOld = queue.makeCommandBuffer()!
        let encOld = cbOld.makeComputeCommandEncoder()!
        encOld.setComputePipelineState(pso.gdpPrepQKVAndGatesPSO)
        encOld.setBuffer(qConvBuf, offset: 0, index: 0)
        encOld.setBuffer(kConvBuf, offset: 0, index: 1)
        encOld.setBuffer(decayLogBuf, offset: 0, index: 2)
        encOld.setBuffer(betaLogBuf, offset: 0, index: 3)
        encOld.setBuffer(aLogBuf, offset: 0, index: 4)
        encOld.setBuffer(dtBiasBuf, offset: 0, index: 5)
        encOld.setBuffer(qNormBuf, offset: 0, index: 6)
        encOld.setBuffer(kNormBuf, offset: 0, index: 7)
        encOld.setBuffer(decayBuf, offset: 0, index: 8)
        encOld.setBuffer(betaBuf, offset: 0, index: 9)
        encOld.setBytes(&totalM, length: 4, index: 10)
        encOld.dispatchThreadgroups(
            MTLSize(width: 6, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encOld.setComputePipelineState(pso.gdpK0V1ColHalfPSO)
        encOld.setBuffer(poolOld, offset: 0, index: 0)
        encOld.setBuffer(specsBuf, offset: 0, index: 1)
        encOld.setBuffer(qNormBuf, offset: 0, index: 2)
        encOld.setBuffer(kNormBuf, offset: 0, index: 3)
        encOld.setBuffer(vConvBuf, offset: 0, index: 4)
        encOld.setBuffer(decayBuf, offset: 0, index: 5)
        encOld.setBuffer(betaBuf, offset: 0, index: 6)
        encOld.setBuffer(woGateBuf, offset: 0, index: 7)
        encOld.setBuffer(oNormBuf, offset: 0, index: 8)
        encOld.setBuffer(gatedOld, offset: 0, index: 9)
        encOld.setBuffer(gateOld, offset: 0, index: 10)
        encOld.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 11)
        encOld.dispatchThreadgroups(
            MTLSize(width: 12, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encOld.memoryBarrier(scope: .buffers)
        encOld.setComputePipelineState(pso.gdpK0V1NormEpiloguePSO)
        encOld.setBuffer(gateOld, offset: 0, index: 0)
        encOld.setBuffer(oNormBuf, offset: 0, index: 1)
        encOld.setBuffer(gatedOld, offset: 0, index: 2)
        encOld.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 3)
        encOld.dispatchThreadgroups(
            MTLSize(width: 6, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        encOld.endEncoding()
        cbOld.commit(); cbOld.waitUntilCompleted()
        XCTAssertNil(cbOld.error)

        let cbNew = queue.makeCommandBuffer()!
        let encNew = cbNew.makeComputeCommandEncoder()!
        encNew.setComputePipelineState(pso.gdpK0V1FusedPrepPSO)
        encNew.setBuffer(poolNew, offset: 0, index: 0)
        encNew.setBuffer(specsBuf, offset: 0, index: 1)
        encNew.setBuffer(qConvBuf, offset: 0, index: 2)
        encNew.setBuffer(kConvBuf, offset: 0, index: 3)
        encNew.setBuffer(decayLogBuf, offset: 0, index: 4)
        encNew.setBuffer(betaLogBuf, offset: 0, index: 5)
        encNew.setBuffer(aLogBuf, offset: 0, index: 6)
        encNew.setBuffer(dtBiasBuf, offset: 0, index: 7)
        encNew.setBuffer(vConvBuf, offset: 0, index: 8)
        encNew.setBuffer(woGateBuf, offset: 0, index: 9)
        encNew.setBuffer(oNormBuf, offset: 0, index: 10)
        encNew.setBuffer(gatedNew, offset: 0, index: 11)
        encNew.setBuffer(gateNew, offset: 0, index: 12)
        encNew.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 13)
        encNew.dispatchThreadgroups(
            MTLSize(width: 12, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encNew.memoryBarrier(scope: .buffers)
        encNew.setComputePipelineState(pso.gdpK0V1NormEpiloguePSO)
        encNew.setBuffer(gateNew, offset: 0, index: 0)
        encNew.setBuffer(oNormBuf, offset: 0, index: 1)
        encNew.setBuffer(gatedNew, offset: 0, index: 2)
        encNew.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 3)
        encNew.dispatchThreadgroups(
            MTLSize(width: 6, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        encNew.endEncoding()
        cbNew.commit(); cbNew.waitUntilCompleted()
        XCTAssertNil(cbNew.error)

        XCTAssertEqual(memcmp(gateOld.contents(), gateNew.contents(), 384 * 4), 0, "gateFloat mismatch")
        XCTAssertEqual(memcmp(gatedOld.contents(), gatedNew.contents(), 384 * 2), 0, "gatedOut mismatch")
        XCTAssertEqual(memcmp(poolOld.contents(), poolNew.contents(), poolBytes), 0, "gdp pool mismatch")
    }
}
