import Foundation
import Metal
import XCTest
import TTDDCore
import TTDDPackage
@testable import TTDDMetal

final class MetalKernelTests: XCTestCase {
    private var ctx: MetalContext!

    override func setUpWithError() throws {
        ctx = try MetalContext()
    }

    // MARK: - M2-1: Inline Q8 GEMV vs FP64 CPU Oracle

    func testInlineQ8GEMVMatchesCPUOracle() throws {
        let M = 128
        let K = 256
        let groups = K / 64
        var rng = SplitMix64(seed: 0x1111)

        // Generate quantized Q8 inline tiles and dequantized FP64 reference weights
        var tileBytes = [UInt8](repeating: 0, count: M * groups * 68)
        var refWeights = [Double](repeating: 0, count: M * K)
        for row in 0..<M {
            for g in 0..<groups {
                let scaleF = Float(rng.nextUnit()) * 0.05 + 0.005
                let biasF = (Float(rng.nextUnit()) - 0.5) * 0.2
                let scBits = BF16.fromFloat(scaleF)
                let biBits = BF16.fromFloat(biasF)
                let sc = Double(BF16.toFloat(scBits))
                let bi = Double(BF16.toFloat(biBits))
                let base = (row * groups + g) * 68
                for i in 0..<64 {
                    let q = UInt8(rng.next() & 0xFF)
                    tileBytes[base + i] = q
                    refWeights[row * K + g * 64 + i] = Double(q) * sc + bi
                }
                tileBytes[base + 64] = UInt8(scBits & 0xFF)
                tileBytes[base + 65] = UInt8(scBits >> 8)
                tileBytes[base + 66] = UInt8(biBits & 0xFF)
                tileBytes[base + 67] = UInt8(biBits >> 8)
            }
        }

        let x = (0..<K).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
        let tilesBuf = try ctx.makeSharedBuffer(byteCount: tileBytes.count)
        let xBuf = try ctx.makeSharedBuffer(byteCount: K * 4)
        let yBuf = try ctx.makeSharedBuffer(byteCount: M * 4)
        tileBytes.withUnsafeBytes { _ = memcpy(tilesBuf.contents(), $0.baseAddress!, tileBytes.count) }
        x.withUnsafeBytes { _ = memcpy(xBuf.contents(), $0.baseAddress!, K * 4) }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        try TTDDMetalOps.encodeInlineQ8GEMV(
            context: ctx, commandBuffer: cb,
            tiles: tilesBuf, x: xBuf, y: yBuf, rows: M, cols: K
        )
        cb.commit()
        cb.waitUntilCompleted()

        let yPtr = yBuf.contents().assumingMemoryBound(to: Float.self)
        var maxErr = 0.0
        for row in 0..<M {
            var expected = 0.0
            for k in 0..<K { expected += refWeights[row * K + k] * Double(x[k]) }
            maxErr = max(maxErr, abs(Double(yPtr[row]) - expected))
        }
        XCTAssertLessThan(maxErr, 1e-3, "Q8 inline GEMV max error too high: \(maxErr)")
    }

    // MARK: - M2-2: 4-Way Sliced Fused 10-Expert MoE vs Un-sliced Whole-Expert CPU Oracle

    func testFourWaySlicedFused10MoEMatchesUnslicedCPUOracle() throws {
        let K = 256 // multiple of 64 (faster test than 2560, identical kernel math)
        let intermediate = 640
        let numSlots = 10
        let kGroups = K / 64
        let cGroups = intermediate / 64 // 10 groups
        var rng = SplitMix64(seed: 0x2222)
        let layout = SlicedExpertLayout()

        let x = (0..<K).map { _ in Float(rng.nextUnit() - 0.5) * 0.5 }
        let weights = (0..<numSlots).map { s in Float(0.05 + 0.01 * Double(s)) }
        let expertIDs: [UInt16] = [0, 1, 2, 3, 17, 128, 255, 300, 411, 511]

        // Generate 10 whole experts in Q4 inline tiles + FP64 reference
        struct WholeExpert {
            var gateTiles: [UInt8] // [640, kGroups * 36]
            var upTiles: [UInt8]   // [640, kGroups * 36]
            var downTiles: [UInt8] // [K, cGroups * 36]
            var gateRef: [Double]
            var upRef: [Double]
            var downRef: [Double]
        }

        func makeQ4Matrix(rows: Int, cols: Int) -> ([UInt8], [Double]) {
            let gCount = cols / 64
            var bytes = [UInt8](repeating: 0, count: rows * gCount * 36)
            var ref = [Double](repeating: 0, count: rows * cols)
            for r in 0..<rows {
                for g in 0..<gCount {
                    let scBits = BF16.fromFloat(Float(rng.nextUnit()) * 0.04 + 0.005)
                    let biBits = BF16.fromFloat((Float(rng.nextUnit()) - 0.5) * 0.1)
                    let sc = Double(BF16.toFloat(scBits))
                    let bi = Double(BF16.toFloat(biBits))
                    let base = (r * gCount + g) * 36
                    for w in 0..<8 {
                        var word: UInt32 = 0
                        for lane in 0..<8 {
                            let q = UInt32(rng.next() & 0xF)
                            word |= q << UInt32(lane * 4)
                            ref[r * cols + g * 64 + w * 8 + lane] = Double(q) * sc + bi
                        }
                        bytes[base + w * 4 + 0] = UInt8(word & 0xFF)
                        bytes[base + w * 4 + 1] = UInt8((word >> 8) & 0xFF)
                        bytes[base + w * 4 + 2] = UInt8((word >> 16) & 0xFF)
                        bytes[base + w * 4 + 3] = UInt8((word >> 24) & 0xFF)
                    }
                    bytes[base + 32] = UInt8(scBits & 0xFF)
                    bytes[base + 33] = UInt8(scBits >> 8)
                    bytes[base + 34] = UInt8(biBits & 0xFF)
                    bytes[base + 35] = UInt8(biBits >> 8)
                }
            }
            return (bytes, ref)
        }

        var experts: [WholeExpert] = []
        for _ in 0..<numSlots {
            let (gt, gr) = makeQ4Matrix(rows: intermediate, cols: K)
            let (ut, ur) = makeQ4Matrix(rows: intermediate, cols: K)
            let (dt, dr) = makeQ4Matrix(rows: K, cols: intermediate)
            experts.append(WholeExpert(gateTiles: gt, upTiles: ut, downTiles: dt, gateRef: gr, upRef: ur, downRef: dr))
        }

        // Compute un-sliced FP64 CPU reference
        var cpuOut = [Double](repeating: 0, count: K)
        for s in 0..<numSlots {
            let e = experts[s]
            var h = [Double](repeating: 0, count: intermediate)
            for c in 0..<intermediate {
                var gd = 0.0, ud = 0.0
                for k in 0..<K {
                    gd += e.gateRef[c * K + k] * Double(x[k])
                    ud += e.upRef[c * K + k] * Double(x[k])
                }
                h[c] = (gd / (1.0 + exp(-gd))) * ud
            }
            for o in 0..<K {
                var acc = 0.0
                for c in 0..<intermediate { acc += e.downRef[o * intermediate + c] * h[c] }
                cpuOut[o] += Double(weights[s]) * acc
            }
        }

        // Now run each of the 4 ranks on Metal using exact Plan V3 192/192/128/128 slices
        let xBuf = try ctx.makeSharedBuffer(byteCount: K * 4)
        x.withUnsafeBytes { _ = memcpy(xBuf.contents(), $0.baseAddress!, K * 4) }

        var rankPartials: [[Float]] = []
        for r in UInt8(0)..<UInt8(4) {
            let rank = Rank(rawValue: r)!
            var slabData = Data()
            var descs: [FusedSliceDescriptor] = []
            var hiddenOff: UInt32 = 0
            let kRowBytes = kGroups * 36

            for s in 0..<numSlots {
                let slice = try layout.routedSlice(layer: 3, expert: expertIDs[s], rank: rank)
                let cStart = Int(slice.channelStart)
                let cCount = Int(slice.channelCount)
                let gStart = cStart / 64
                let gCount = cCount / 64

                let gateUpOff = UInt64(slabData.count)
                for row in 0..<cCount {
                    let srcRow = cStart + row
                    let gRange = (srcRow * kRowBytes)..<((srcRow + 1) * kRowBytes)
                    slabData.append(contentsOf: experts[s].gateTiles[gRange])
                    slabData.append(contentsOf: experts[s].upTiles[gRange])
                }
                let downOff = UInt64(slabData.count)
                let fullDownRowBytes = cGroups * 36
                for outRow in 0..<K {
                    let rowStart = outRow * fullDownRowBytes + gStart * 36
                    slabData.append(contentsOf: experts[s].downTiles[rowStart..<(rowStart + gCount * 36)])
                }
                descs.append(FusedSliceDescriptor(
                    gateUpByteOffset: gateUpOff,
                    downByteOffset: downOff,
                    channelCount: UInt32(cCount),
                    hiddenOffset: hiddenOff,
                    routingWeight: weights[s]
                ))
                hiddenOff += UInt32(cCount)
            }

            let slabBuf = try ctx.makeSharedBuffer(byteCount: slabData.count)
            slabData.copyBytes(to: slabBuf.contents().assumingMemoryBound(to: UInt8.self), count: slabData.count)
            let descBuf = try ctx.makeSharedBuffer(byteCount: descs.count * MemoryLayout<FusedSliceDescriptor>.stride)
            descs.withUnsafeBytes { _ = memcpy(descBuf.contents(), $0.baseAddress!, $0.count) }
            let hiddenBuf = try ctx.makeSharedBuffer(byteCount: Int(hiddenOff) * 4)
            let outBuf = try ctx.makeSharedBuffer(byteCount: K * 4)

            let cb = ctx.commandQueue.makeCommandBuffer()!
            try TTDDMetalOps.encodeFusedSlicedMoE(
                context: ctx, commandBuffer: cb,
                slab: slabBuf, descriptors: descBuf,
                numSlots: numSlots, maxChannelCount: 192,
                x: xBuf, hidden: hiddenBuf, outVec: outBuf, hiddenDim: K
            )
            cb.commit()
            cb.waitUntilCompleted()

            let ptr = outBuf.contents().assumingMemoryBound(to: Float.self)
            rankPartials.append(Array(UnsafeBufferPointer(start: ptr, count: K)))
        }

        // Canonical fixed-rank all-reduce sum: ((p0 + p1) + (p2 + p3))
        var maxErr = 0.0
        for o in 0..<K {
            let gpuVal = Double((rankPartials[0][o] + rankPartials[1][o]) + (rankPartials[2][o] + rankPartials[3][o]))
            maxErr = max(maxErr, abs(gpuVal - cpuOut[o]))
        }
        XCTAssertLessThan(maxErr, 1e-3, "4-way sliced fused MoE diverged from un-sliced CPU oracle: \(maxErr)")
    }

    // MARK: - M2-3: GDN Per-Head [128] Gated RMSNorm vs CPU Oracle

    func testGDNPerHeadRMSNormMatchesCPUOracle() throws {
        let hv = 12
        let dv = 128
        let eps: Float = 1e-6
        var rng = SplitMix64(seed: 0x3333)

        let y = (0..<(hv * dv)).map { _ in Float(rng.nextUnit() - 0.5) * 4.0 }
        let z = (0..<(hv * dv)).map { _ in Float(rng.nextUnit() - 0.5) * 4.0 }
        let wBF16 = (0..<dv).map { _ in BF16.fromFloat(Float(rng.nextUnit()) * 1.5 + 0.5) }

        let yBuf = try ctx.makeSharedBuffer(byteCount: y.count * 4)
        let zBuf = try ctx.makeSharedBuffer(byteCount: z.count * 4)
        let wBuf = try ctx.makeSharedBuffer(byteCount: wBF16.count * 2)
        let outBuf = try ctx.makeSharedBuffer(byteCount: y.count * 4)
        y.withUnsafeBytes { _ = memcpy(yBuf.contents(), $0.baseAddress!, $0.count) }
        z.withUnsafeBytes { _ = memcpy(zBuf.contents(), $0.baseAddress!, $0.count) }
        wBF16.withUnsafeBytes { _ = memcpy(wBuf.contents(), $0.baseAddress!, $0.count) }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        try TTDDMetalOps.encodeGDNPerHeadNorm(
            context: ctx, commandBuffer: cb,
            y: yBuf, z: zBuf, weightBF16: wBuf, out: outBuf,
            vHeads: hv, headDim: dv, eps: eps
        )
        cb.commit()
        cb.waitUntilCompleted()

        let outPtr = outBuf.contents().assumingMemoryBound(to: Float.self)
        var maxErr = 0.0
        for h in 0..<hv {
            var sumSq = 0.0
            for i in 0..<dv {
                let v = Double(y[h * dv + i])
                sumSq += v * v
            }
            let invRms = 1.0 / sqrt(sumSq / Double(dv) + Double(eps))
            for i in 0..<dv {
                let idx = h * dv + i
                let w = Double(BF16.toFloat(wBF16[i]))
                let sig = 1.0 / (1.0 + exp(-Double(z[idx])))
                let expected = Double(y[idx]) * invRms * w * sig
                maxErr = max(maxErr, abs(Double(outPtr[idx]) - expected))
            }
        }
        XCTAssertLessThan(maxErr, 1e-4, "GDN per-head RMSNorm max error: \(maxErr)")
    }

    // MARK: - M2-3: HC Grouped RMSNorm & Write Inject

    func testHCGroupedRMSNormAndWriteInjectMatchCPUOracle() throws {
        let D = 2560
        let eps: Float = 1e-6
        var rng = SplitMix64(seed: 0x4444)

        let wide = (0..<(4 * D)).map { _ in Float(rng.nextUnit() - 0.5) * 3.0 }
        let gamma = (0..<(4 * D)).map { _ in BF16.fromFloat(Float(rng.nextUnit()) + 0.5) }
        let blockOut = (0..<D).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
        let inject: [Float] = [0.4, 1.1, 1.8, 0.7]

        let wideBuf = try ctx.makeSharedBuffer(byteCount: wide.count * 4)
        let gammaBuf = try ctx.makeSharedBuffer(byteCount: gamma.count * 2)
        let normBuf = try ctx.makeSharedBuffer(byteCount: wide.count * 4)
        let blockBuf = try ctx.makeSharedBuffer(byteCount: D * 4)
        let injectBuf = try ctx.makeSharedBuffer(byteCount: 16)
        wide.withUnsafeBytes { _ = memcpy(wideBuf.contents(), $0.baseAddress!, $0.count) }
        gamma.withUnsafeBytes { _ = memcpy(gammaBuf.contents(), $0.baseAddress!, $0.count) }
        blockOut.withUnsafeBytes { _ = memcpy(blockBuf.contents(), $0.baseAddress!, $0.count) }
        inject.withUnsafeBytes { _ = memcpy(injectBuf.contents(), $0.baseAddress!, $0.count) }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        try TTDDMetalOps.encodeHCGroupedRMSNorm(
            context: ctx, commandBuffer: cb,
            wide: wideBuf, gammaBF16: gammaBuf, out: normBuf, hiddenDim: D, eps: eps
        )
        try TTDDMetalOps.encodeHCWriteInject(
            context: ctx, commandBuffer: cb,
            wide: wideBuf, blockOut: blockBuf, inject: injectBuf, hiddenDim: D
        )
        cb.commit()
        cb.waitUntilCompleted()

        let normPtr = normBuf.contents().assumingMemoryBound(to: Float.self)
        let widePtr = wideBuf.contents().assumingMemoryBound(to: Float.self)
        var maxNormErr = 0.0
        var maxWriteErr = 0.0
        for s in 0..<4 {
            var sumSq = 0.0
            for i in 0..<D {
                let v = Double(wide[s * D + i])
                sumSq += v * v
            }
            let invRms = 1.0 / sqrt(sumSq / Double(D) + Double(eps))
            for i in 0..<D {
                let idx = s * D + i
                let expNorm = Double(wide[idx]) * invRms * Double(BF16.toFloat(gamma[idx]))
                maxNormErr = max(maxNormErr, abs(Double(normPtr[idx]) - expNorm))
                let expWide = Double(wide[idx]) + Double(blockOut[i]) * Double(inject[s])
                maxWriteErr = max(maxWriteErr, abs(Double(widePtr[idx]) - expWide))
            }
        }
        XCTAssertLessThan(maxNormErr, 1e-4)
        XCTAssertLessThan(maxWriteErr, 1e-5)
    }

    func testGDNConvAndDeltaDecodeMatchCPUOracle() throws {
        var rng = SplitMix64(seed: 0x5555)
        let channels = 512
        let x = (0..<channels).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
        let initState = (0..<(channels * 3)).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
        let wBF16 = (0..<(channels * 4)).map { _ in BF16.fromFloat(Float(rng.nextUnit() - 0.5)) }

        let xBuf = try ctx.makeSharedBuffer(byteCount: x.count * 4)
        let sBuf = try ctx.makeSharedBuffer(byteCount: initState.count * 4)
        let wBuf = try ctx.makeSharedBuffer(byteCount: wBF16.count * 2)
        let outBuf = try ctx.makeSharedBuffer(byteCount: channels * 4)
        x.withUnsafeBytes { _ = memcpy(xBuf.contents(), $0.baseAddress!, $0.count) }
        initState.withUnsafeBytes { _ = memcpy(sBuf.contents(), $0.baseAddress!, $0.count) }
        wBF16.withUnsafeBytes { _ = memcpy(wBuf.contents(), $0.baseAddress!, $0.count) }

        let cb1 = ctx.commandQueue.makeCommandBuffer()!
        try TTDDMetalOps.encodeGDNConvDecode(
            context: ctx, commandBuffer: cb1,
            x: xBuf, state: sBuf, weightBF16: wBuf, out: outBuf, channels: channels
        )
        cb1.commit()
        cb1.waitUntilCompleted()

        let outPtr = outBuf.contents().assumingMemoryBound(to: Float.self)
        var maxConvErr = 0.0
        for c in 0..<channels {
            let acc = Double(initState[c * 3 + 0]) * Double(BF16.toFloat(wBF16[c * 4 + 0]))
                    + Double(initState[c * 3 + 1]) * Double(BF16.toFloat(wBF16[c * 4 + 1]))
                    + Double(initState[c * 3 + 2]) * Double(BF16.toFloat(wBF16[c * 4 + 2]))
                    + Double(x[c]) * Double(BF16.toFloat(wBF16[c * 4 + 3]))
            let expected = acc / (1.0 + exp(-acc))
            maxConvErr = max(maxConvErr, abs(Double(outPtr[c]) - expected))
        }
        XCTAssertLessThan(maxConvErr, 1e-5)

        // Delta rule decode test: H=4, Dk=128, Dv=128
        let H = 4, Dk = 128, Dv = 128
        let q = (0..<(H * Dk)).map { _ in Float(rng.nextUnit() - 0.5) * 0.2 }
        let k = (0..<(H * Dk)).map { _ in Float(rng.nextUnit() - 0.5) * 0.2 }
        let v = (0..<(H * Dv)).map { _ in Float(rng.nextUnit() - 0.5) * 0.2 }
        let decay = (0..<H).map { _ in Float(0.85 + rng.nextUnit() * 0.1) }
        let beta = (0..<H).map { _ in Float(0.1 + rng.nextUnit() * 0.4) }
        var cpuState = (0..<(H * Dk * Dv)).map { _ in Float(rng.nextUnit() - 0.5) * 0.1 }

        let qB = try ctx.makeSharedBuffer(byteCount: q.count * 4)
        let kB = try ctx.makeSharedBuffer(byteCount: k.count * 4)
        let vB = try ctx.makeSharedBuffer(byteCount: v.count * 4)
        let dB = try ctx.makeSharedBuffer(byteCount: decay.count * 4)
        let bB = try ctx.makeSharedBuffer(byteCount: beta.count * 4)
        let stB = try ctx.makeSharedBuffer(byteCount: cpuState.count * 4)
        let yB = try ctx.makeSharedBuffer(byteCount: H * Dv * 4)
        q.withUnsafeBytes { _ = memcpy(qB.contents(), $0.baseAddress!, $0.count) }
        k.withUnsafeBytes { _ = memcpy(kB.contents(), $0.baseAddress!, $0.count) }
        v.withUnsafeBytes { _ = memcpy(vB.contents(), $0.baseAddress!, $0.count) }
        decay.withUnsafeBytes { _ = memcpy(dB.contents(), $0.baseAddress!, $0.count) }
        beta.withUnsafeBytes { _ = memcpy(bB.contents(), $0.baseAddress!, $0.count) }
        cpuState.withUnsafeBytes { _ = memcpy(stB.contents(), $0.baseAddress!, $0.count) }

        let cb2 = ctx.commandQueue.makeCommandBuffer()!
        try TTDDMetalOps.encodeGDNDeltaDecode(
            context: ctx, commandBuffer: cb2,
            q: qB, k: kB, v: vB, decay: dB, beta: bB, state: stB, y: yB,
            localHeads: H, keyDim: Dk, valueDim: Dv
        )
        cb2.commit()
        cb2.waitUntilCompleted()

        let yPtr = yB.contents().assumingMemoryBound(to: Float.self)
        var maxDeltaErr = 0.0
        for h in 0..<H {
            for j in 0..<Dv {
                var pred = 0.0
                for i in 0..<Dk {
                    let idx = (h * Dk + i) * Dv + j
                    cpuState[idx] *= decay[h]
                    pred += Double(cpuState[idx]) * Double(k[h * Dk + i])
                }
                let delta = (Double(v[h * Dv + j]) - pred) * Double(beta[h])
                var outJ = 0.0
                for i in 0..<Dk {
                    let idx = (h * Dk + i) * Dv + j
                    cpuState[idx] += Float(Double(k[h * Dk + i]) * delta)
                    outJ += Double(cpuState[idx]) * Double(q[h * Dk + i])
                }
                maxDeltaErr = max(maxDeltaErr, abs(Double(yPtr[h * Dv + j]) - outJ))
            }
        }
        XCTAssertLessThan(maxDeltaErr, 1e-4)
    }

    func testQSARopeKV8AndSparseAttentionDecode() throws {
        var rng = SplitMix64(seed: 0x6666)
        let Hq = 4, Hkv = 2, headDim = 128, rotaryDim = 64, seqLen = 8
        let kCache = try ctx.makeSharedBuffer(byteCount: seqLen * Hkv * headDim)
        let kScales = try ctx.makeSharedBuffer(byteCount: seqLen * Hkv * 2)
        let vCache = try ctx.makeSharedBuffer(byteCount: seqLen * Hkv * headDim)
        let vScales = try ctx.makeSharedBuffer(byteCount: seqLen * Hkv * 2)

        let qBuf = try ctx.makeSharedBuffer(byteCount: Hq * headDim * 4)
        let kBuf = try ctx.makeSharedBuffer(byteCount: Hkv * headDim * 4)
        let vBuf = try ctx.makeSharedBuffer(byteCount: Hkv * headDim * 4)

        for pos in 0..<seqLen {
            let q = (0..<(Hq * headDim)).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
            let k = (0..<(Hkv * headDim)).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
            let v = (0..<(Hkv * headDim)).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
            q.withUnsafeBytes { _ = memcpy(qBuf.contents(), $0.baseAddress!, $0.count) }
            k.withUnsafeBytes { _ = memcpy(kBuf.contents(), $0.baseAddress!, $0.count) }
            v.withUnsafeBytes { _ = memcpy(vBuf.contents(), $0.baseAddress!, $0.count) }

            let cb = ctx.commandQueue.makeCommandBuffer()!
            try TTDDMetalOps.encodeQSARopeAndKV8Write(
                context: ctx, commandBuffer: cb,
                q: qBuf, k: kBuf, v: vBuf,
                kCache: kCache, kScales: kScales, vCache: vCache, vScales: vScales,
                numQHeads: Hq, numKVHeads: Hkv, headDim: headDim, rotaryDim: rotaryDim, position: pos
            )
            cb.commit()
            cb.waitUntilCompleted()
        }

        let scoresBuf = try ctx.makeSharedBuffer(byteCount: seqLen * 4)
        let idxBuf = try ctx.makeSharedBuffer(byteCount: 4 * 4)
        let outBuf = try ctx.makeSharedBuffer(byteCount: Hq * headDim * 4)
        let indices: [UInt32] = [0, 2, 5, 7]
        indices.withUnsafeBytes { _ = memcpy(idxBuf.contents(), $0.baseAddress!, $0.count) }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        try TTDDMetalOps.encodeQSAIndexerPoolScore(
            context: ctx, commandBuffer: cb,
            qIdx: qBuf, kCache: kCache, kScales: kScales, scores: scoresBuf,
            seqLen: seqLen, numKVHeads: Hkv, headDim: headDim, kvHead: 0
        )
        try TTDDMetalOps.encodeQSASparseAttentionDecode(
            context: ctx, commandBuffer: cb,
            q: qBuf, kCache: kCache, kScales: kScales, vCache: vCache, vScales: vScales,
            indices: idxBuf, out: outBuf,
            numQHeads: Hq, numKVHeads: Hkv, headDim: headDim, topK: indices.count
        )
        cb.commit()
        cb.waitUntilCompleted()

        let outPtr = outBuf.contents().assumingMemoryBound(to: Float.self)
        for i in 0..<(Hq * headDim) {
            XCTAssertTrue(outPtr[i].isFinite, "Non-finite attention output at \(i)")
        }
    }

    func testPLEGateAndConvMatchesCPUOracle() throws {
        var rng = SplitMix64(seed: 0x7777)
        let D = 2560
        let x = (0..<D).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
        let gate = (0..<D).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }
        let ple = (0..<D).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }

        let xB = try ctx.makeSharedBuffer(byteCount: D * 4)
        let gB = try ctx.makeSharedBuffer(byteCount: D * 4)
        let pB = try ctx.makeSharedBuffer(byteCount: D * 4)
        x.withUnsafeBytes { _ = memcpy(xB.contents(), $0.baseAddress!, $0.count) }
        gate.withUnsafeBytes { _ = memcpy(gB.contents(), $0.baseAddress!, $0.count) }
        ple.withUnsafeBytes { _ = memcpy(pB.contents(), $0.baseAddress!, $0.count) }

        let cb = ctx.commandQueue.makeCommandBuffer()!
        try TTDDMetalOps.encodePLEGateAndConv(context: ctx, commandBuffer: cb, x: xB, gate: gB, ple: pB, hiddenDim: D)
        cb.commit()
        cb.waitUntilCompleted()

        let xPtr = xB.contents().assumingMemoryBound(to: Float.self)
        var maxErr = 0.0
        for i in 0..<D {
            let g = Double(gate[i])
            let expected = Double(x[i]) + (g / (1.0 + exp(-g))) * Double(ple[i])
            maxErr = max(maxErr, abs(Double(xPtr[i]) - expected))
        }
        XCTAssertLessThan(maxErr, 1e-5)
    }
}

private struct SplitMix64 {
    var state: UInt64
    init(seed: UInt64) { self.state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func nextUnit() -> Double {
        Double(next() >> 11) / Double(1 << 53)
    }
}
