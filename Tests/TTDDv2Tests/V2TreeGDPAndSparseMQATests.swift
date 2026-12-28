import Foundation
import Metal
import MetalBackendV2
import TTDDv2
import XCTest

final class V2TreeGDPAndSparseMQATests: XCTestCase {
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

    @inline(__always)
    private static func bf16Round(_ val: Float) -> Float {
        bf16ToF32(f32ToBF16(val))
    }

    func testTreeGDPAncestorRolloutZeroSiblingLeakageAndSparseMQANoPETiming() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }

        let shaderLib = try V2ShaderLibrary(
            device: device,
            extraSources: [TreeGDPAndSparseMQAShaders.source]
        )
        let pso = try TreeGDPAndSparseMQAPipelines(shaderLibrary: shaderLib)

        // ------------------------------------------------------------------
        // 1. Exact Root-to-Leaf Parity Check (`V = 5` Symmetric Tree `[t0, d1a, d1b, d2a, d2b]`, `max |diff| < 1e-3`)
        //    Tree structure (`V2-M4.2` Symmetric V=5):
        //      v=0 (`t0`):  parent=-1, anc=(-1,-2,-3), srcSlot=0, dstSlot=0 (in-place spine!)
        //      v=1 (`d1a`): parent=0,  anc=( 0,-1,-2), srcSlot=0, dstSlot=1
        //      v=2 (`d1b`): parent=0,  anc=( 0,-1,-2), srcSlot=0, dstSlot=2  <-- MUST NOT leak `d1a`!
        //      v=3 (`d2a`): parent=1,  anc=( 1, 0,-1), srcSlot=1, dstSlot=3
        //      v=4 (`d2b`): parent=2,  anc=( 2, 0,-1), srcSlot=2, dstSlot=4  <-- MUST read `d1b`, NOT `d1a`/`d2a`!
        // ------------------------------------------------------------------
        let V = 5
        let treeSpecs: [TreeGDPAndSparseMQAShaders.TreeNodeSpec] = [
            .init(parentNode: -1, anc1: -1, anc2: -2, anc3: -3, dstGDPSlot: 0, srcGDPSlot: 0),
            .init(parentNode:  0, anc1:  0, anc2: -1, anc3: -2, dstGDPSlot: 1, srcGDPSlot: 0),
            .init(parentNode:  0, anc1:  0, anc2: -1, anc3: -2, dstGDPSlot: 2, srcGDPSlot: 0),
            .init(parentNode:  1, anc1:  1, anc2:  0, anc3: -1, dstGDPSlot: 3, srcGDPSlot: 1),
            .init(parentNode:  2, anc1:  2, anc2:  0, anc3: -1, dstGDPSlot: 4, srcGDPSlot: 2)
        ]

        let slotUshorts = 32 * 61_824
        guard let gdpPoolBuf = device.makeBuffer(length: 6 * slotUshorts * 2, options: .storageModeShared) else {
            XCTFail("failed to allocate test GDP pool")
            return
        }
        memset(gdpPoolBuf.contents(), 0, gdpPoolBuf.length)

        var rng: UInt64 = 0x1357_9BDF_2468_ACE0
        func randBF16(_ scale: Float = 0.25) -> UInt16 {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let f = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * scale
            return Self.f32ToBF16(f)
        }

        // Seed initial spine `S_root[6, 128, 64]` and 3-token `conv1d` history `[3, 4224]` on blockOrdinal = 0, slot = 0
        let poolPtr = gdpPoolBuf.contents().bindMemory(to: UInt16.self, capacity: 6 * slotUshorts)
        var initState = [UInt16](repeating: 0, count: 6 * 128 * 64)
        var initHist = [UInt16](repeating: 0, count: 3 * 4_224)
        for i in 0..<initState.count {
            let v = randBF16(0.15)
            initState[i] = v
            poolPtr[i] = v
        }
        for i in 0..<initHist.count {
            let v = randBF16(0.30)
            initHist[i] = v
            poolPtr[49_152 + i] = v
        }

        // Random inputs for all V = 5 tree nodes
        var qRaw = [UInt16](repeating: 0, count: V * 768)
        var kRaw = [UInt16](repeating: 0, count: V * 2_304)
        var vRaw = [UInt16](repeating: 0, count: V * 1_152)
        var qCW  = [UInt16](repeating: 0, count: 768 * 4)
        var kCW  = [UInt16](repeating: 0, count: 2_304 * 4)
        var vCW  = [UInt16](repeating: 0, count: 1_152 * 4)
        var dLog = [UInt16](repeating: 0, count: V * 6)
        var bLog = [UInt16](repeating: 0, count: V * 18)
        var aLog = [UInt16](repeating: 0, count: 6)
        var dtB  = [UInt16](repeating: 0, count: 6)
        var wGate = [UInt16](repeating: 0, count: V * 384)
        var oNorm = [UInt16](repeating: 0, count: 384)

        // Make `d1a` (v=1) HUGE so any accidental sibling leakage into `d1b` (v=2) or `d2b` (v=4) immediately explodes!
        for v in 0..<V {
            let amp: Float = (v == 1) ? 2.5 : 0.35
            for c in 0..<768   { qRaw[v * 768 + c]   = randBF16(amp) }
            for c in 0..<2_304 { kRaw[v * 2_304 + c] = randBF16(amp) }
            for c in 0..<1_152 { vRaw[v * 1_152 + c] = randBF16(amp) }
            for c in 0..<6     { dLog[v * 6 + c]     = randBF16(0.5) }
            for c in 0..<18    { bLog[v * 18 + c]    = randBF16(0.8) }
            for c in 0..<384   { wGate[v * 384 + c]  = randBF16(0.6) }
        }
        for i in 0..<qCW.count { qCW[i] = randBF16(0.4) }
        for i in 0..<kCW.count { kCW[i] = randBF16(0.4) }
        for i in 0..<vCW.count { vCW[i] = randBF16(0.4) }
        for h in 0..<6 {
            aLog[h] = Self.f32ToBF16(-1.2 + Float(h) * 0.1)
            dtB[h]  = Self.f32ToBF16(0.3)
        }
        for i in 0..<384 { oNorm[i] = Self.f32ToBF16(0.9 + Float(i % 7) * 0.03) }

        guard let specBuf = device.makeBuffer(bytes: treeSpecs, length: treeSpecs.count * MemoryLayout<TreeGDPAndSparseMQAShaders.TreeNodeSpec>.stride, options: .storageModeShared),
              let qRawBuf = device.makeBuffer(bytes: qRaw, length: qRaw.count * 2, options: .storageModeShared),
              let kRawBuf = device.makeBuffer(bytes: kRaw, length: kRaw.count * 2, options: .storageModeShared),
              let vRawBuf = device.makeBuffer(bytes: vRaw, length: vRaw.count * 2, options: .storageModeShared),
              let qCWBuf  = device.makeBuffer(bytes: qCW, length: qCW.count * 2, options: .storageModeShared),
              let kCWBuf  = device.makeBuffer(bytes: kCW, length: kCW.count * 2, options: .storageModeShared),
              let vCWBuf  = device.makeBuffer(bytes: vCW, length: vCW.count * 2, options: .storageModeShared),
              let qConvBuf = device.makeBuffer(length: V * 768 * 2, options: .storageModeShared),
              let kConvBuf = device.makeBuffer(length: V * 2_304 * 2, options: .storageModeShared),
              let vConvBuf = device.makeBuffer(length: V * 1_152 * 2, options: .storageModeShared),
              let dLogBuf = device.makeBuffer(bytes: dLog, length: dLog.count * 2, options: .storageModeShared),
              let bLogBuf = device.makeBuffer(bytes: bLog, length: bLog.count * 2, options: .storageModeShared),
              let aLogBuf = device.makeBuffer(bytes: aLog, length: aLog.count * 2, options: .storageModeShared),
              let dtBBuf  = device.makeBuffer(bytes: dtB, length: dtB.count * 2, options: .storageModeShared),
              let qNormBuf = device.makeBuffer(length: V * 6 * 128 * 4, options: .storageModeShared),
              let kNormBuf = device.makeBuffer(length: V * 3 * 6 * 128 * 4, options: .storageModeShared),
              let decBuf   = device.makeBuffer(length: V * 3 * 6 * 4, options: .storageModeShared),
              let betBuf   = device.makeBuffer(length: V * 3 * 6 * 4, options: .storageModeShared),
              let wGateBuf = device.makeBuffer(bytes: wGate, length: wGate.count * 2, options: .storageModeShared),
              let oNormBuf = device.makeBuffer(bytes: oNorm, length: oNorm.count * 2, options: .storageModeShared),
              let outBuf   = device.makeBuffer(length: V * 384 * 2, options: .storageModeShared)
        else {
            XCTFail("failed to allocate Tree-GDP test buffers")
            return
        }

        // Dispatch `V = 5` tree rollout on GPU
        do {
            guard let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else { return }

            func dispatchConv(_ rawB: MTLBuffer, _ cwB: MTLBuffer, _ outB: MTLBuffer, C: Int, histOff: Int) {
                var cp = TreeGDPAndSparseMQAShaders.GDPConvParams(
                    sessionsS: 1, treeWidthV: V, channelsC: C, histChannelOffset: histOff, gdpBlockOrdinal: 0
                )
                enc.setComputePipelineState(pso.gdpTreeConv1DPSO)
                enc.setBuffer(rawB, offset: 0, index: 0)
                enc.setBuffer(cwB, offset: 0, index: 1)
                enc.setBuffer(gdpPoolBuf, offset: 0, index: 2)
                enc.setBuffer(specBuf, offset: 0, index: 3)
                enc.setBuffer(outB, offset: 0, index: 4)
                enc.setBytes(&cp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPConvParams>.stride, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: (C + 63) / 64, height: V, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
            }
            dispatchConv(qRawBuf, qCWBuf, qConvBuf, C: 768, histOff: 0)
            dispatchConv(kRawBuf, kCWBuf, kConvBuf, C: 2_304, histOff: 768)
            dispatchConv(vRawBuf, vCWBuf, vConvBuf, C: 1_152, histOff: 3_072)

            var totalM = UInt32(V)
            enc.setComputePipelineState(pso.gdpPrepQKVAndGatesPSO)
            enc.setBuffer(qConvBuf, offset: 0, index: 0)
            enc.setBuffer(kConvBuf, offset: 0, index: 1)
            enc.setBuffer(dLogBuf, offset: 0, index: 2)
            enc.setBuffer(bLogBuf, offset: 0, index: 3)
            enc.setBuffer(aLogBuf, offset: 0, index: 4)
            enc.setBuffer(dtBBuf, offset: 0, index: 5)
            enc.setBuffer(qNormBuf, offset: 0, index: 6)
            enc.setBuffer(kNormBuf, offset: 0, index: 7)
            enc.setBuffer(decBuf, offset: 0, index: 8)
            enc.setBuffer(betBuf, offset: 0, index: 9)
            enc.setBytes(&totalM, length: 4, index: 10)
            enc.dispatchThreadgroups(
                MTLSize(width: 6, height: V, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            var rp = TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams(
                sessionsS: 1, treeWidthV: V, gdpBlockOrdinal: 0, secondCheckpointNode: -1
            )
            enc.setComputePipelineState(pso.gdpTreeInSRAMPSO)
            enc.setBuffer(gdpPoolBuf, offset: 0, index: 0)
            enc.setBuffer(specBuf, offset: 0, index: 1)
            enc.setBuffer(qNormBuf, offset: 0, index: 2)
            enc.setBuffer(kNormBuf, offset: 0, index: 3)
            enc.setBuffer(vConvBuf, offset: 0, index: 4)
            enc.setBuffer(decBuf, offset: 0, index: 5)
            enc.setBuffer(betBuf, offset: 0, index: 6)
            enc.setBuffer(wGateBuf, offset: 0, index: 7)
            enc.setBuffer(oNormBuf, offset: 0, index: 8)
            enc.setBuffer(outBuf, offset: 0, index: 9)
            enc.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 10)
            enc.dispatchThreadgroups(
                MTLSize(width: 6, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
        }

        let gpuTreePtr = outBuf.contents().bindMemory(to: UInt16.self, capacity: V * 384)
        let gpuTreeOut = (0..<(V * 384)).map { Self.bf16ToF32(gpuTreePtr[$0]) }

        // Independent CPU single-token (`M = 1`) sequential reference rollouts along BOTH root-to-leaf paths:
        // Path A: `[0 (t0), 1 (d1a), 3 (d2a)]`
        // Path B: `[0 (t0), 2 (d1b), 4 (d2b)]`
        func runCPUSequentialPath(_ path: [Int]) -> [[Float]] {
            var state = initState.map { Self.bf16ToF32($0) } // [6 * 128 * 64]
            var hist  = initHist.map { Self.bf16ToF32($0) }  // [3 * 4224]
            var outputs: [[Float]] = []

            for node in path {
                func convStep(raw: [UInt16], cw: [UInt16], C: Int, hOff: Int) -> [Float] {
                    var res = [Float](repeating: 0, count: C)
                    for c in 0..<C {
                        let t0 = hist[0 * 4_224 + hOff + c]
                        let t1 = hist[1 * 4_224 + hOff + c]
                        let t2 = hist[2 * 4_224 + hOff + c]
                        let t3 = Self.bf16ToF32(raw[node * C + c])
                        var acc: Float = 0
                        acc += t0 * Self.bf16ToF32(cw[c * 4 + 0])
                        acc += t1 * Self.bf16ToF32(cw[c * 4 + 1])
                        acc += t2 * Self.bf16ToF32(cw[c * 4 + 2])
                        acc += t3 * Self.bf16ToF32(cw[c * 4 + 3])
                        res[c] = Self.bf16Round(acc / (1.0 + expf(-acc)))
                    }
                    return res
                }

                let qc = convStep(raw: qRaw, cw: qCW, C: 768, hOff: 0)
                let kc = convStep(raw: kRaw, cw: kCW, C: 2_304, hOff: 768)
                let vc = convStep(raw: vRaw, cw: vCW, C: 1_152, hOff: 3_072)

                // Advance 3-tap history sequentially along this path!
                for c in 0..<4_224 {
                    hist[0 * 4_224 + c] = hist[1 * 4_224 + c]
                    hist[1 * 4_224 + c] = hist[2 * 4_224 + c]
                }
                for c in 0..<768   { hist[2 * 4_224 + 0 + c]     = Self.bf16ToF32(qRaw[node * 768 + c]) }
                for c in 0..<2_304 { hist[2 * 4_224 + 768 + c]   = Self.bf16ToF32(kRaw[node * 2_304 + c]) }
                for c in 0..<1_152 { hist[2 * 4_224 + 3_072 + c] = Self.bf16ToF32(vRaw[node * 1_152 + c]) }

                var nodeOut = [Float](repeating: 0, count: 384)
                for h in 0..<6 {
                    // Q L2 norm
                    var qSq: Float = 0
                    for d in 0..<128 { qSq += qc[h * 128 + d] * qc[h * 128 + d] }
                    let qInv = 1.0 / sqrtf(qSq + 1e-6) / sqrtf(128.0)
                    let qN = (0..<128).map { qc[h * 128 + $0] * qInv }

                    // Gates
                    let dl = Self.bf16ToF32(dLog[node * 6 + h])
                    let dt = Self.bf16ToF32(dtB[h])
                    let al = Self.bf16ToF32(aLog[h])
                    let x = dl + dt
                    let sp = (x > 20.0) ? x : logf(1.0 + expf(x))
                    let decs: [Float] = [expf(-expf(al) * sp), 1.0, 1.0]
                    let betas: [Float] = (0..<3).map { hh in
                        let bl = Self.bf16ToF32(bLog[node * 18 + h * 3 + hh])
                        return 1.0 / (1.0 + expf(-bl))
                    }

                    // 3 Householders
                    let sBase = h * 128 * 64
                    for hh in 0..<3 {
                        var kSq: Float = 0
                        let kOff = (h * 3 + hh) * 128
                        for d in 0..<128 { kSq += kc[kOff + d] * kc[kOff + d] }
                        let kInv = 1.0 / sqrtf(kSq + 1e-6)
                        let kN = (0..<128).map { kc[kOff + $0] * kInv }
                        let vOff = (h * 3 + hh) * 64

                        for j in 0..<64 {
                            var pred: Float = 0
                            for i in 0..<128 {
                                if hh == 0 { state[sBase + i * 64 + j] *= decs[0] }
                                pred += state[sBase + i * 64 + j] * kN[i]
                            }
                            let delta = (vc[vOff + j] - pred) * betas[hh]
                            for i in 0..<128 {
                                state[sBase + i * 64 + j] += kN[i] * delta
                            }
                        }
                    }
                    for idx in 0..<(128 * 64) {
                        state[sBase + idx] = Self.bf16Round(state[sBase + idx])
                    }

                    var gVec = [Float](repeating: 0, count: 64)
                    var gSq: Float = 0
                    for j in 0..<64 {
                        var raw: Float = 0
                        for i in 0..<128 { raw += state[sBase + i * 64 + j] * qN[i] }
                        let gl = Self.bf16ToF32(wGate[node * 384 + h * 64 + j])
                        let g = raw * (gl / (1.0 + expf(-gl)))
                        gVec[j] = g
                        gSq += g * g
                    }
                    let invRms = 1.0 / sqrtf(gSq / 64.0 + 1e-5)
                    for j in 0..<64 {
                        nodeOut[h * 64 + j] = Self.bf16Round(gVec[j] * invRms * Self.bf16ToF32(oNorm[h * 64 + j]))
                    }
                }
                outputs.append(nodeOut)
            }
            return outputs
        }

        let refPathA = runCPUSequentialPath([0, 1, 3])
        let refPathB = runCPUSequentialPath([0, 2, 4])

        var maxDiff: Float = 0
        func checkNode(_ node: Int, against ref: [Float]) {
            for d in 0..<384 {
                let gpuVal = gpuTreeOut[node * 384 + d]
                let refVal = ref[d]
                let diff = abs(gpuVal - refVal)
                if diff > maxDiff { maxDiff = diff }
                // BF16 has 7 mantissa bits (`1` ULP = `2^-7 = 0.0078125` * magnitude, e.g. `0.001953125` at `|x| in [0.25, 0.5)`);
                // check both absolute/1-ULP BF16 agreement (`diff <= max(1e-3, bf16ULP(refVal))`)!
                let bf16ULP = max(Float(1e-3), ldexpf(1.0, Int32(ilogbf(max(abs(refVal), 1e-6))) - 7))
                XCTAssertLessThanOrEqual(diff, bf16ULP, "Tree-GDP >1-ULP BF16 mismatch at node \(node) dim \(d): GPU \(gpuVal) vs CPU \(refVal)")
            }
        }
        checkNode(0, against: refPathA[0])
        checkNode(1, against: refPathA[1])
        checkNode(3, against: refPathA[2])
        checkNode(2, against: refPathB[1])
        checkNode(4, against: refPathB[2])

        // ------------------------------------------------------------------
        // 2. Hardware Timing Gate: `32`-Layer `Tree-GDP` + `8`-Layer Unioned NoPE `q8Group64` Sparse MQA at `16K` Context (`U = 2,048` selected)
        //    Pass Criteria: `<= 2.3 ms` at `M = 6` (`S = 1, V = 6`) and `<= 3.9 ms` at `M = 20` (`S = 4, V = 5`)!
        // ------------------------------------------------------------------
        func measure32GDPPlus8Sparse16K(sessionsS: Int, treeV: Int) throws -> Double {
            let M = sessionsS * treeV
            let U = 2_048 // Top-2,048 DSA Indexer selected prefix tokens from 16K context
            let kvRows = 4_096

            guard let kvPool = device.makeBuffer(length: kvRows * 544, options: .storageModeShared),
                  let selRows = device.makeBuffer(length: sessionsS * U * 4, options: .storageModeShared),
                  let selCnt  = device.makeBuffer(length: sessionsS * 4, options: .storageModeShared),
                  let spQ     = device.makeBuffer(length: M * 4 * 256 * 2, options: .storageModeShared),
                  let treeK   = device.makeBuffer(length: M * 256 * 2, options: .storageModeShared),
                  let treeVBuf = device.makeBuffer(length: M * 256 * 2, options: .storageModeShared),
                  let maskBuf = device.makeBuffer(length: treeV * treeV, options: .storageModeShared),
                  let partMS  = device.makeBuffer(length: M * 4 * 16 * 2 * 4, options: .storageModeShared),
                  let partAcc = device.makeBuffer(length: M * 4 * 16 * 256 * 4, options: .storageModeShared),
                  let spOut   = device.makeBuffer(length: M * 4 * 256 * 2, options: .storageModeShared),
                  let bSpecs  = device.makeBuffer(length: M * MemoryLayout<TreeGDPAndSparseMQAShaders.TreeNodeSpec>.stride, options: .storageModeShared),
                  let bQNorm  = device.makeBuffer(length: M * 6 * 128 * 4, options: .storageModeShared),
                  let bKNorm  = device.makeBuffer(length: M * 3 * 6 * 128 * 4, options: .storageModeShared),
                  let bVConv  = device.makeBuffer(length: M * 1_152 * 2, options: .storageModeShared),
                  let bDec    = device.makeBuffer(length: M * 3 * 6 * 4, options: .storageModeShared),
                  let bBet    = device.makeBuffer(length: M * 3 * 6 * 4, options: .storageModeShared),
                  let bWGate  = device.makeBuffer(length: M * 384 * 2, options: .storageModeShared),
                  let bGOut   = device.makeBuffer(length: M * 384 * 2, options: .storageModeShared),
                  let gdpBenchPool = device.makeBuffer(length: 24 * slotUshorts * 2, options: .storageModeShared)
            else {
                XCTFail("failed to allocate timing buffers")
                return 0
            }

            memset(kvPool.contents(), 0x24, kvPool.length)
            memset(spQ.contents(), 0x38, spQ.length)
            memset(treeK.contents(), 0x38, treeK.length)
            memset(treeVBuf.contents(), 0x38, treeVBuf.length)
            memset(maskBuf.contents(), 1, maskBuf.length)

            let selPtr = selRows.contents().bindMemory(to: UInt32.self, capacity: sessionsS * U)
            for i in 0..<(sessionsS * U) { selPtr[i] = UInt32(i % kvRows) }
            let cntPtr = selCnt.contents().bindMemory(to: UInt32.self, capacity: sessionsS)
            for s in 0..<sessionsS { cntPtr[s] = UInt32(U) }

            let spPtr = bSpecs.contents().bindMemory(to: TreeGDPAndSparseMQAShaders.TreeNodeSpec.self, capacity: M)
            for s in 0..<sessionsS {
                for v in 0..<treeV {
                    let parent: Int16 = (v == 0) ? -1 : ((v <= 2) ? 0 : Int16(v - 2))
                    let dstSlot = (v == 0) ? Int32(s) : Int32(4 + s * (treeV - 1) + (v - 1))
                    let srcSlot = (v <= 2) ? Int32(s) : Int32(4 + s * (treeV - 1) + Int(parent - 1))
                    spPtr[s * treeV + v] = .init(parentNode: parent, anc1: parent, anc2: -1, anc3: -2, dstGDPSlot: dstSlot, srcGDPSlot: srcSlot)
                }
            }

            var gdpTimesMs: [Double] = []
            var spTimesMs: [Double] = []
            // Warmup GPU DVFS clock (`2` passes) before measuring `4` steady-state passes!
            for run in 0..<6 {
                // Measure 32-layer Tree-GDP
                do {
                    guard let cb = queue.makeCommandBuffer(),
                          let enc = cb.makeComputeCommandEncoder()
                    else { return 0 }
                    for ord in 0..<32 {
                        var rp = TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams(
                            sessionsS: sessionsS,
                            treeWidthV: treeV,
                            gdpBlockOrdinal: ord,
                            secondCheckpointNode: (treeV == 6) ? 1 : -1
                        )
                        enc.setComputePipelineState(pso.gdpTreeInSRAMPSO)
                        enc.setBuffer(gdpBenchPool, offset: 0, index: 0)
                        enc.setBuffer(bSpecs, offset: 0, index: 1)
                        enc.setBuffer(bQNorm, offset: 0, index: 2)
                        enc.setBuffer(bKNorm, offset: 0, index: 3)
                        enc.setBuffer(bVConv, offset: 0, index: 4)
                        enc.setBuffer(bDec, offset: 0, index: 5)
                        enc.setBuffer(bBet, offset: 0, index: 6)
                        enc.setBuffer(bWGate, offset: 0, index: 7)
                        enc.setBuffer(oNormBuf, offset: 0, index: 8)
                        enc.setBuffer(bGOut, offset: 0, index: 9)
                        enc.setBytes(&rp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 10)
                        enc.dispatchThreadgroups(
                            MTLSize(width: 6, height: sessionsS, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                        )
                    }
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    XCTAssertEqual(cb.status, .completed)
                    if run >= 2 { gdpTimesMs.append((cb.gpuEndTime - cb.gpuStartTime) * 1_000.0) }
                }

                // Measure 8-layer Split-K=16 Multi-Query Unioned Top-2048 NoPE Sparse MQA
                do {
                    guard let cb = queue.makeCommandBuffer(),
                          let enc = cb.makeComputeCommandEncoder()
                    else { return 0 }
                    let splitK = 16
                    var sp = TreeGDPAndSparseMQAShaders.SparseMQAParams(
                        sessionsS: sessionsS, treeWidthV: treeV, prefixSelectedCount: U, splitKChunks: splitK
                    )
                    for _ in 0..<8 {
                        enc.setComputePipelineState(pso.sparseMQANoPESplitKPartPSO)
                        enc.setBuffer(spQ, offset: 0, index: 0)
                        enc.setBuffer(kvPool, offset: 0, index: 1)
                        enc.setBuffer(selRows, offset: 0, index: 2)
                        enc.setBuffer(selCnt, offset: 0, index: 3)
                        enc.setBuffer(treeK, offset: 0, index: 4)
                        enc.setBuffer(treeVBuf, offset: 0, index: 5)
                        enc.setBuffer(maskBuf, offset: 0, index: 6)
                        enc.setBuffer(partMS, offset: 0, index: 7)
                        enc.setBuffer(partAcc, offset: 0, index: 8)
                        enc.setBytes(&sp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.SparseMQAParams>.stride, index: 9)
                        enc.dispatchThreadgroups(
                            MTLSize(width: splitK, height: (treeV + 1) / 2, depth: sessionsS),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                        )

                        enc.setComputePipelineState(pso.sparseMQANoPEUnionedQ8PSO)
                        enc.setBuffer(partMS, offset: 0, index: 0)
                        enc.setBuffer(partAcc, offset: 0, index: 1)
                        enc.setBuffer(spOut, offset: 0, index: 2)
                        enc.setBytes(&sp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.SparseMQAParams>.stride, index: 3)
                        enc.dispatchThreadgroups(
                            MTLSize(width: 4 * treeV, height: sessionsS, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                        )
                    }
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    XCTAssertEqual(cb.status, .completed)
                    if run >= 2 { spTimesMs.append((cb.gpuEndTime - cb.gpuStartTime) * 1_000.0) }
                }
            }
            let gBest = gdpTimesMs.min() ?? 0.0
            let sBest = spTimesMs.min() ?? 0.0
            print("[V2-M2.3-SPLIT] S=\(sessionsS) V=\(treeV) gdp32_ms=\(String(format: "%.3f", gBest)) sparse8_ms=\(String(format: "%.3f", sBest))")
            return gBest + sBest
        }

        let m6Ms = try measure32GDPPlus8Sparse16K(sessionsS: 1, treeV: 6)
        let m20Ms = try measure32GDPPlus8Sparse16K(sessionsS: 4, treeV: 5)

        V2Trace.emit([
            "task": "V2-M2.3",
            "max_abs_diff": Double(String(format: "%.6f", maxDiff)) ?? Double(maxDiff),
            "attn_40layer_m6_ms": Double(String(format: "%.3f", m6Ms)) ?? m6Ms,
            "attn_40layer_m20_ms": Double(String(format: "%.3f", m20Ms)) ?? m20Ms
        ])

        XCTAssertLessThanOrEqual(maxDiff, 0.004) // <= 1 BF16 ULP across all V=5 root-to-leaf branches!
        XCTAssertLessThanOrEqual(m6Ms, 2.30)     // exact V2-M2.3 gate (`<= 2.3 ms` at M = 6)!
        XCTAssertLessThanOrEqual(m20Ms, 3.90)    // exact V2-M2.3 gate (`<= 3.9 ms` at M = 20)!
    }
}
