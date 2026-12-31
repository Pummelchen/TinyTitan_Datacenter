import Foundation
import Metal
import MetalBackendV2
import TTDDv2
import XCTest

final class V2TreeGDPWidthCoverageTests: XCTestCase {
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

    private static func makeTemplate(parent: [Int], names: [String]) -> V2TreeTemplate {
        let V = parent.count
        var depth = [Int](repeating: 0, count: V)
        var anc1 = [Int](repeating: -1, count: V)
        var anc2 = [Int](repeating: -2, count: V)
        var anc3 = [Int](repeating: -3, count: V)
        var spine = [Bool](repeating: false, count: V)
        spine[0] = true
        for v in 0..<V {
            if v == 0 {
                anc1[v] = -1
                anc2[v] = -2
                anc3[v] = -3
                continue
            }
            let p = parent[v]
            depth[v] = depth[p] + 1
            anc1[v] = p
            if depth[v] == 1 {
                anc2[v] = -1
                anc3[v] = -2
            } else {
                anc2[v] = parent[p]
                anc3[v] = depth[v] == 2 ? -1 : parent[parent[p]]
            }
        }
        return V2TreeTemplate(
            activeSessionRange: 1...1,
            treeWidthV: V,
            draftHopsK: depth.max() ?? 0,
            nodeNames: names,
            parentIdx: parent,
            depthOffset: depth,
            isPrimarySpine: spine,
            anc1: anc1,
            anc2: anc2,
            anc3: anc3
        )
    }

    func testV1ToV4AndV6RootToLeafParity() throws {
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

        let cases: [(V2TreeTemplate, [[Int]])] = [
            (Self.makeTemplate(parent: [-1], names: ["t0"]), [[0]]),
            (V2SpeculativeTree.dualWaveSessionsV2, [[0, 1]]),
            (V2SpeculativeTree.dualWaveSessionsV3, [[0, 1, 2]]),
            (Self.makeTemplate(parent: [-1, 0, 0, 1], names: ["t0", "d1a", "d1b", "d2a"]),
             [[0, 1, 3], [0, 2]]),
            (V2SpeculativeTree.singleSessionV6,
             [[0, 1, 3, 5], [0, 1, 4], [0, 2]])
        ]
        for (template, paths) in cases {
            XCTAssertTrue(V2SpeculativeTree.validate(template), "invalid coverage template V=\(template.treeWidthV)")
            try runCase(template, paths: paths, device: device, queue: queue, pso: pso)
        }
    }

    private func runCase(
        _ template: V2TreeTemplate,
        paths: [[Int]],
        device: MTLDevice,
        queue: MTLCommandQueue,
        pso: TreeGDPAndSparseMQAPipelines
    ) throws {
        let V = template.treeWidthV
        let slotUshorts = 32 * 61_824
        let slotCount = V + 1
        guard let pool = device.makeBuffer(
            length: slotCount * slotUshorts * 2,
            options: .storageModeShared
        ) else {
            XCTFail("failed to allocate GDP pool for V=\(V)")
            return
        }
        memset(pool.contents(), 0, pool.length)
        let poolPtr = pool.contents().bindMemory(to: UInt16.self, capacity: slotCount * slotUshorts)

        var rng: UInt64 = 0x1357_9BDF_2468_ACE0 &+ UInt64(V)
        func randBF16(_ scale: Float = 0.25) -> UInt16 {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            let f = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * scale
            return Self.f32ToBF16(f)
        }

        var initialState = [UInt16](repeating: 0, count: 6 * 128 * 64)
        var initialHist = [UInt16](repeating: 0, count: 3 * 4_224)
        for i in 0..<initialState.count {
            let value = randBF16(0.15)
            initialState[i] = value
            poolPtr[i] = value
        }
        for i in 0..<initialHist.count {
            let value = randBF16(0.30)
            initialHist[i] = value
            poolPtr[49_152 + i] = value
        }

        var qRaw = [UInt16](repeating: 0, count: V * 768)
        var kRaw = [UInt16](repeating: 0, count: V * 2_304)
        var vRaw = [UInt16](repeating: 0, count: V * 1_152)
        var qCW = [UInt16](repeating: 0, count: 768 * 4)
        var kCW = [UInt16](repeating: 0, count: 2_304 * 4)
        var vCW = [UInt16](repeating: 0, count: 1_152 * 4)
        var dLog = [UInt16](repeating: 0, count: V * 6)
        var bLog = [UInt16](repeating: 0, count: V * 18)
        var aLog = [UInt16](repeating: 0, count: 6)
        var dtB = [UInt16](repeating: 0, count: 6)
        var wGate = [UInt16](repeating: 0, count: V * 384)
        var oNorm = [UInt16](repeating: 0, count: 384)
        for v in 0..<V {
            let amplitude: Float = (v == 1 && V > 1) ? 1.5 : 0.35
            for c in 0..<768 { qRaw[v * 768 + c] = randBF16(amplitude) }
            for c in 0..<2_304 { kRaw[v * 2_304 + c] = randBF16(amplitude) }
            for c in 0..<1_152 { vRaw[v * 1_152 + c] = randBF16(amplitude) }
            for c in 0..<6 { dLog[v * 6 + c] = randBF16(0.5) }
            for c in 0..<18 { bLog[v * 18 + c] = randBF16(0.8) }
            for c in 0..<384 { wGate[v * 384 + c] = randBF16(0.6) }
        }
        for i in 0..<qCW.count { qCW[i] = randBF16(0.4) }
        for i in 0..<kCW.count { kCW[i] = randBF16(0.4) }
        for i in 0..<vCW.count { vCW[i] = randBF16(0.4) }
        for h in 0..<6 {
            aLog[h] = Self.f32ToBF16(-1.2 + Float(h) * 0.1)
            dtB[h] = Self.f32ToBF16(0.3)
        }
        for i in 0..<384 { oNorm[i] = Self.f32ToBF16(0.9 + Float(i % 7) * 0.03) }

        let specs = (0..<V).map { v -> TreeGDPAndSparseMQAShaders.TreeNodeSpec in
            let parent = template.parentIdx[v]
            return .init(
                parentNode: Int16(parent),
                anc1: Int16(template.anc1[v]),
                anc2: Int16(template.anc2[v]),
                anc3: Int16(template.anc3[v]),
                dstGDPSlot: Int32(v),
                srcGDPSlot: Int32(max(parent, 0))
            )
        }

        func makeBuffer<T>(_ values: [T]) -> MTLBuffer {
            values.withUnsafeBytes { raw in
                device.makeBuffer(
                    bytes: raw.baseAddress!,
                    length: values.count * MemoryLayout<T>.stride,
                    options: .storageModeShared
                )!
            }
        }
        func makeEmpty(_ count: Int, _ stride: Int) -> MTLBuffer {
            device.makeBuffer(length: count * stride, options: .storageModeShared)!
        }

        let specBuf = makeBuffer(specs)
        let qRawBuf = makeBuffer(qRaw)
        let kRawBuf = makeBuffer(kRaw)
        let vRawBuf = makeBuffer(vRaw)
        let qCWBuf = makeBuffer(qCW)
        let kCWBuf = makeBuffer(kCW)
        let vCWBuf = makeBuffer(vCW)
        let dLogBuf = makeBuffer(dLog)
        let bLogBuf = makeBuffer(bLog)
        let aLogBuf = makeBuffer(aLog)
        let dtBBuf = makeBuffer(dtB)
        let wGateBuf = makeBuffer(wGate)
        let oNormBuf = makeBuffer(oNorm)
        let qConvBuf = makeEmpty(V * 768, 2)
        let kConvBuf = makeEmpty(V * 2_304, 2)
        let vConvBuf = makeEmpty(V * 1_152, 2)
        let qNormBuf = makeEmpty(V * 6 * 128, 4)
        let kNormBuf = makeEmpty(V * 3 * 6 * 128, 4)
        let decBuf = makeEmpty(V * 3 * 6, 4)
        let betBuf = makeEmpty(V * 3 * 6, 4)
        let outBuf = makeEmpty(V * 384, 2)

        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            XCTFail("failed to create coverage command encoder for V=\(V)")
            return
        }
        func dispatchConv(_ rawB: MTLBuffer, _ cwB: MTLBuffer, _ outB: MTLBuffer, C: Int, histOff: Int) {
            var cp = TreeGDPAndSparseMQAShaders.GDPConvParams(
                sessionsS: 1,
                treeWidthV: V,
                channelsC: C,
                histChannelOffset: histOff,
                gdpBlockOrdinal: 0
            )
            enc.setComputePipelineState(pso.gdpTreeConv1DPSO)
            enc.setBuffer(rawB, offset: 0, index: 0)
            enc.setBuffer(cwB, offset: 0, index: 1)
            enc.setBuffer(pool, offset: 0, index: 2)
            enc.setBuffer(specBuf, offset: 0, index: 3)
            enc.setBuffer(outB, offset: 0, index: 4)
            enc.setBytes(&cp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPConvParams>.stride, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (C + 255) / 256, height: V, depth: 1),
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
            sessionsS: 1,
            treeWidthV: V,
            gdpBlockOrdinal: 0,
            secondCheckpointNode: V > 1 ? 1 : -1
        )
        enc.setComputePipelineState(pso.gdpTreeInSRAMPSO)
        enc.setBuffer(pool, offset: 0, index: 0)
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

        let gpuPtr = outBuf.contents().bindMemory(to: UInt16.self, capacity: V * 384)
        let gpuOut = (0..<(V * 384)).map { Self.bf16ToF32(gpuPtr[$0]) }
        for i in 0..<initialHist.count {
            XCTAssertEqual(poolPtr[49_152 + i], initialHist[i], "live history changed for V=\(V)")
        }

        func cpuPath(_ path: [Int]) -> (outputs: [[Float]], states: [[Float]]) {
            var state = initialState.map { Self.bf16ToF32($0) }
            var hist = initialHist.map { Self.bf16ToF32($0) }
            var outputs: [[Float]] = []
            var states: [[Float]] = []
            for node in path {
                func convStep(raw: [UInt16], cw: [UInt16], C: Int, hOff: Int) -> [Float] {
                    var result = [Float](repeating: 0, count: C)
                    for c in 0..<C {
                        let t0 = hist[hOff + c]
                        let t1 = hist[4_224 + hOff + c]
                        let t2 = hist[2 * 4_224 + hOff + c]
                        let t3 = Self.bf16ToF32(raw[node * C + c])
                        var acc: Float = 0
                        acc += t0 * Self.bf16ToF32(cw[c * 4])
                        acc += t1 * Self.bf16ToF32(cw[c * 4 + 1])
                        acc += t2 * Self.bf16ToF32(cw[c * 4 + 2])
                        acc += t3 * Self.bf16ToF32(cw[c * 4 + 3])
                        result[c] = Self.bf16Round(acc / (1.0 + expf(-acc)))
                    }
                    return result
                }
                let qc = convStep(raw: qRaw, cw: qCW, C: 768, hOff: 0)
                let kc = convStep(raw: kRaw, cw: kCW, C: 2_304, hOff: 768)
                let vc = convStep(raw: vRaw, cw: vCW, C: 1_152, hOff: 3_072)
                for c in 0..<4_224 {
                    hist[c] = hist[4_224 + c]
                    hist[4_224 + c] = hist[2 * 4_224 + c]
                }
                for c in 0..<768 { hist[2 * 4_224 + c] = Self.bf16ToF32(qRaw[node * 768 + c]) }
                for c in 0..<2_304 { hist[2 * 4_224 + 768 + c] = Self.bf16ToF32(kRaw[node * 2_304 + c]) }
                for c in 0..<1_152 { hist[2 * 4_224 + 3_072 + c] = Self.bf16ToF32(vRaw[node * 1_152 + c]) }

                var nodeOut = [Float](repeating: 0, count: 384)
                for h in 0..<6 {
                    var qSq: Float = 0
                    for d in 0..<128 { qSq += qc[h * 128 + d] * qc[h * 128 + d] }
                    let qInv = 1.0 / sqrtf(qSq + 1e-6) / sqrtf(128.0)
                    let qN = (0..<128).map { qc[h * 128 + $0] * qInv }
                    let dl = Self.bf16ToF32(dLog[node * 6 + h])
                    let dt = Self.bf16ToF32(dtB[h])
                    let al = Self.bf16ToF32(aLog[h])
                    let x = dl + dt
                    let sp = x > 20.0 ? x : logf(1.0 + expf(x))
                    let decays: [Float] = [expf(-expf(al) * sp), 1.0, 1.0]
                    let betas: [Float] = (0..<3).map { hh in
                        let bl = Self.bf16ToF32(bLog[node * 18 + h * 3 + hh])
                        return 1.0 / (1.0 + expf(-bl))
                    }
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
                                if hh == 0 { state[sBase + i * 64 + j] *= decays[0] }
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
                    var gValues = [Float](repeating: 0, count: 64)
                    var gSq: Float = 0
                    for j in 0..<64 {
                        var raw: Float = 0
                        for i in 0..<128 { raw += state[sBase + i * 64 + j] * qN[i] }
                        let gate = Self.bf16ToF32(wGate[node * 384 + h * 64 + j])
                        let g = raw * (gate / (1.0 + expf(-gate)))
                        gValues[j] = g
                        gSq += g * g
                    }
                    let invRms = 1.0 / sqrtf(gSq / 64.0 + 1e-5)
                    for j in 0..<64 {
                        nodeOut[h * 64 + j] = Self.bf16Round(
                            gValues[j] * invRms * Self.bf16ToF32(oNorm[h * 64 + j]))
                    }
                }
                outputs.append(nodeOut)
                states.append(state)
            }
            return (outputs, states)
        }

        var referenceOut: [[Float]?] = Array(repeating: nil, count: V)
        var referenceState: [[Float]?] = Array(repeating: nil, count: V)
        for path in paths {
            let result = cpuPath(path)
            for (depth, node) in path.enumerated() {
                if referenceOut[node] == nil {
                    referenceOut[node] = result.outputs[depth]
                    referenceState[node] = result.states[depth]
                }
            }
        }

        var maxOutputDiff: Float = 0
        var maxStateDiff: Float = 0
        var maxNode = -1
        var maxDim = -1
        for node in 0..<V {
            guard let expected = referenceOut[node], let expectedState = referenceState[node] else {
                XCTFail("missing CPU path result for V=\(V) node=\(node)")
                continue
            }
            for d in 0..<384 {
                let diff = abs(gpuOut[node * 384 + d] - expected[d])
                if diff > maxOutputDiff {
                    maxOutputDiff = diff
                    maxNode = node
                    maxDim = d
                }
            }
            for i in 0..<initialState.count {
                let gpuValue = Self.bf16ToF32(poolPtr[node * slotUshorts + i])
                maxStateDiff = max(maxStateDiff, abs(gpuValue - expectedState[i]))
            }
        }
        print(String(format: "[V2-M2.3-COVERAGE] V=%d max_output_diff=%.9f max_state_diff=%.9f node=%d dim=%d", V, maxOutputDiff, maxStateDiff, maxNode, maxDim))
        XCTAssertLessThan(maxOutputDiff, 0.001, "strict output parity failed for V=\(V)")
        XCTAssertLessThan(maxStateDiff, 0.001, "recurrent-state parity failed for V=\(V)")
        V2Trace.emit([
            "task": "V2-M2.3-COVERAGE",
            "tree_width": V,
            "max_output_diff": Double(maxOutputDiff),
            "max_state_diff": Double(maxStateDiff)
        ])
    }
}
