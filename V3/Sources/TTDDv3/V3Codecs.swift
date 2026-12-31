import Accelerate
import Foundation

/// Reference CPU encoders and decoders for `Q8_G32` and `HOBBIT-2D32` (Variant D: per-layer `1,024 x 4D`
/// codebook in `codebooks4d_v2.bin` + fixed-stride `Float16` outliers + `Float16` row gains `gamma_r`).
///
/// Placed in `Sources/TTDDv2/` so both `ttdd-pack-v2` (`V2-M0.2`) and `TTDDv2Tests` (`V2-M0.2` / `V2-M2.2`
/// GPU-vs-CPU bit-exact parity tests) share one authoritative implementation.
public enum Q8G32Codec {
    public static let groupSize: Int = 32

    /// Returns true if a `manifest.json` tensor should be quantized to `Q8_G32` in `trunk_v2.bin`.
    ///
    /// Locked `Rev 9` `V2-M0.2` rule (`340` tensors):
    /// Every 2-D text-trunk tensor whose column count is a multiple of `32`, EXCEPT names ending in:
    /// - `conv1d.weight`
    /// - `.gate.weight` (router; note `wo_gate.weight` does NOT end in `.gate.weight` and IS quantized)
    /// - `w_beta.weight`
    /// - `w_decay.weight`
    /// - `weights_proj.weight`
    public static func shouldQuantizeTrunkTensor(name: String, shape: [Int]) -> Bool {
        guard shape.count == 2, shape[0] > 0, shape[1] > 0, shape[1] % groupSize == 0 else {
            return false
        }
        if name.hasSuffix("conv1d.weight")
            || name.hasSuffix(".gate.weight")
            || name.hasSuffix("w_beta.weight")
            || name.hasSuffix("w_decay.weight")
            || name.hasSuffix("weights_proj.weight")
        {
            return false
        }
        return true
    }

    /// Returns true if a `manifest.json` tensor belongs to `trunk_v2.bin` (excluding embeddings and vision).
    public static func isTextTrunkTensor(name: String) -> Bool {
        if name == "tok_embeddings.weight" { return false }
        if name.hasPrefix("vision_")
            || name.hasPrefix("patch_merger.")
            || name.hasPrefix("pre_mm_projector_norm.")
        {
            return false
        }
        return true
    }

    /// Quantizes row-major `Float` matrix `[rows, cols]` (`cols % 32 == 0`) into planar `Q8_G32`:
    /// `Int8 qs[rows * cols]` followed by `UInt16 (Float16 bitPattern) d[rows * (cols / 32)]`.
    public static func quantizePlanar(
        weights: UnsafeBufferPointer<Float>,
        rows: Int,
        cols: Int
    ) -> (qs: [Int8], scalesFP16: [UInt16]) {
        precondition(cols > 0 && cols % groupSize == 0 && weights.count == rows * cols)
        let groupsPerRow = cols / groupSize
        let totalGroups = rows * groupsPerRow
        var qs = [Int8](repeating: 0, count: rows * cols)
        var scales = [UInt16](repeating: 0, count: totalGroups)

        qs.withUnsafeMutableBufferPointer { qBuf in
            scales.withUnsafeMutableBufferPointer { sBuf in
                let qPtr = qBuf.baseAddress!
                let sPtr = sBuf.baseAddress!
                let wPtr = weights.baseAddress!
                for g in 0..<totalGroups {
                    let base = g * groupSize
                    var maxAbs: Float = 0
                    for i in 0..<groupSize {
                        let a = abs(wPtr[base + i])
                        if a > maxAbs { maxAbs = a }
                    }
                    let dF16 = Float16(maxAbs / 127.0)
                    sPtr[g] = dF16.bitPattern
                    let d = Float(dF16)
                    if d > 0 {
                        let inv = 1.0 / d
                        for i in 0..<groupSize {
                            let scaled = (wPtr[base + i] * inv).rounded(.toNearestOrEven)
                            let clamped = min(127.0, max(-127.0, scaled))
                            qPtr[base + i] = Int8(clamped)
                        }
                    }
                }
            }
        }
        return (qs, scales)
    }

    /// Quantizes one `[cols]` embedding row (`cols = 3072`) into row-contiguous `Q8_G32`:
    /// `3,072 B Int8` + `192 B Float16` = `3,264 B`.
    public static func quantizeContiguousRow(
        row: UnsafeBufferPointer<Float>,
        into dst: UnsafeMutablePointer<UInt8>
    ) {
        let cols = row.count
        precondition(cols % groupSize == 0)
        let groups = cols / groupSize
        let qOut = UnsafeMutableRawPointer(dst).assumingMemoryBound(to: Int8.self)
        let sOut = UnsafeMutableRawPointer(dst.advanced(by: cols)).assumingMemoryBound(to: UInt16.self)
        let src = row.baseAddress!

        for g in 0..<groups {
            let base = g * groupSize
            var maxAbs: Float = 0
            for i in 0..<groupSize {
                let a = abs(src[base + i])
                if a > maxAbs { maxAbs = a }
            }
            let d16 = Float16(maxAbs / 127.0)
            sOut[g] = d16.bitPattern
            let d = Float(d16)
            if d > 0 {
                let inv = 1.0 / d
                for i in 0..<groupSize {
                    let scaled = (src[base + i] * inv).rounded(.toNearestOrEven)
                    qOut[base + i] = Int8(min(127.0, max(-127.0, scaled)))
                }
            } else {
                for i in 0..<groupSize { qOut[base + i] = 0 }
            }
        }
    }

    public static func dequantizeContiguousRow(
        src: UnsafePointer<UInt8>,
        cols: Int,
        into dst: UnsafeMutablePointer<Float>
    ) {
        let groups = cols / groupSize
        let qIn = UnsafeRawPointer(src).assumingMemoryBound(to: Int8.self)
        let sIn = UnsafeRawPointer(src.advanced(by: cols)).assumingMemoryBound(to: UInt16.self)
        for g in 0..<groups {
            let d = Float(Float16(bitPattern: UInt16(littleEndian: sIn[g])))
            let base = g * groupSize
            for i in 0..<groupSize {
                dst[base + i] = Float(qIn[base + i]) * d
            }
        }
    }

    public static func dequantizePlanarReference(
        qs: UnsafeBufferPointer<Int8>,
        scalesFP16: UnsafeBufferPointer<UInt16>,
        rows: Int,
        cols: Int
    ) -> [Float] {
        let groupsPerRow = cols / groupSize
        let totalGroups = rows * groupsPerRow
        var out = [Float](repeating: 0, count: rows * cols)
        out.withUnsafeMutableBufferPointer { oBuf in
            let oPtr = oBuf.baseAddress!
            let qPtr = qs.baseAddress!
            let sPtr = scalesFP16.baseAddress!
            for g in 0..<totalGroups {
                let d = Float(Float16(bitPattern: sPtr[g]))
                let base = g * groupSize
                for i in 0..<groupSize {
                    oPtr[base + i] = Float(qPtr[base + i]) * d
                }
            }
        }
        return out
    }

    /// Computes exact double-accumulated cosine similarity between original and dequantized planar `Q8_G32`.
    public static func cosineSimilarity(
        original: UnsafeBufferPointer<Float>,
        qs: UnsafeBufferPointer<Int8>,
        scalesFP16: UnsafeBufferPointer<UInt16>
    ) -> Double {
        let totalGroups = scalesFP16.count
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        let wPtr = original.baseAddress!
        let qPtr = qs.baseAddress!
        let sPtr = scalesFP16.baseAddress!
        for g in 0..<totalGroups {
            let d = Double(Float(Float16(bitPattern: sPtr[g])))
            let base = g * groupSize
            for i in 0..<groupSize {
                let a = Double(wPtr[base + i])
                let b = Double(qPtr[base + i]) * d
                dot += a * b
                normA += a * a
                normB += b * b
            }
        }
        if normA == 0 && normB == 0 { return 1.0 }
        if normA == 0 || normB == 0 { return 0.0 }
        return dot / (normA.squareRoot() * normB.squareRoot())
    }
}

// MARK: - Locked `HOBBIT-2D32` Variant-D (`1,024 x 4D` Per-Layer Codebook + Fixed Outliers) Codec

private struct SendableConstPtr<T>: @unchecked Sendable {
    let ptr: UnsafePointer<T>
}

private struct SendableMutPtr<T>: @unchecked Sendable {
    let ptr: UnsafeMutablePointer<T>
}

public enum Hobbit2D32Codec {
    public static let e2m1Table: [Float] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    ]

    /// All `65,536` 4D points in `[-6, 6]^4` (`4 x 4` bytes per point = `1,048,576 B`).
    public static let points4D: [Float] = {
        let n = 65_536
        var pts = [Float](repeating: 0, count: n * 4)
        for bin in 0..<n {
            pts[bin * 4 + 0] = e2m1Table[(bin >> 12) & 15]
            pts[bin * 4 + 1] = e2m1Table[(bin >> 8) & 15]
            pts[bin * 4 + 2] = e2m1Table[(bin >> 4) & 15]
            pts[bin * 4 + 3] = e2m1Table[bin & 15]
        }
        return pts
    }()

    @inline(__always)
    public static func canonicalNibble(_ c: UInt8) -> Int {
        c == 8 ? 0 : Int(c & 0x0F)
    }

    @inline(__always)
    public static func e8m0Scale(_ e: UInt8) -> Float {
        Float(bitPattern: UInt32(e) << 23)
    }

    @inline(__always)
    public static func roundFP16(_ x: Float) -> Float16 {
        Float16(max(-65_504.0, min(65_504.0, x)))
    }

    /// Packs `8` 10-bit centroid indices (`0..<1024`) into `10` little-endian bytes (`80` bits).
    @inline(__always)
    public static func pack8x10Bit(_ indices: UnsafePointer<UInt16>, into dst: UnsafeMutablePointer<UInt8>) {
        // Group g uses bits 10*g ..< 10*g + 10:
        // Lo 40 bits (g = 0..3) + Hi 40 bits (g = 4..7)
        let lo40: UInt64 =
            (UInt64(indices[0] & 0x3FF) << 0)
            | (UInt64(indices[1] & 0x3FF) << 10)
            | (UInt64(indices[2] & 0x3FF) << 20)
            | (UInt64(indices[3] & 0x3FF) << 30)
        let hi40: UInt64 =
            (UInt64(indices[4] & 0x3FF) << 0)
            | (UInt64(indices[5] & 0x3FF) << 10)
            | (UInt64(indices[6] & 0x3FF) << 20)
            | (UInt64(indices[7] & 0x3FF) << 30)

        dst[0] = UInt8(truncatingIfNeeded: lo40 >> 0)
        dst[1] = UInt8(truncatingIfNeeded: lo40 >> 8)
        dst[2] = UInt8(truncatingIfNeeded: lo40 >> 16)
        dst[3] = UInt8(truncatingIfNeeded: lo40 >> 24)
        dst[4] = UInt8(truncatingIfNeeded: lo40 >> 32)
        dst[5] = UInt8(truncatingIfNeeded: hi40 >> 0)
        dst[6] = UInt8(truncatingIfNeeded: hi40 >> 8)
        dst[7] = UInt8(truncatingIfNeeded: hi40 >> 16)
        dst[8] = UInt8(truncatingIfNeeded: hi40 >> 24)
        dst[9] = UInt8(truncatingIfNeeded: hi40 >> 32)
    }

    /// Unpacks `8` 10-bit centroid indices using the exact Metal `ushort[5]` formula from `V2-M0.2` / `V2-M2.2`:
    /// `uint b = 10u*g; uint w = b >> 4; uint sh = b & 15u; uint v = (uint(u16[w]) | (uint(u16[min(w+1u,4u)]) << 16)) >> sh; idx = v & 1023u;`
    @inline(__always)
    public static func unpack8x10Bit(_ src: UnsafePointer<UInt8>, into outIndices: UnsafeMutablePointer<UInt16>) {
        // Use an explicit five-element array rather than relying on tuple storage layout.  The
        // five-ushort window is the exact Metal extraction formula in V2-M2.2.
        var words = [UInt16](repeating: 0, count: 5)
        for i in 0..<5 {
            words[i] = UInt16(src[2 * i]) | (UInt16(src[2 * i + 1]) << 8)
        }
        for g in 0..<8 {
            let b = 10 * g
            let w = b >> 4
            let sh = b & 15
            let lo = UInt32(words[w])
            let hi = UInt32(words[min(w + 1, 4)])
            let v = (lo | (hi << 16)) >> sh
            outIndices[g] = UInt16(v & 1023)
        }
    }

    /// Generic little-endian `8 x indexBits` packer (`bits = 10/11/12` -> 10/11/12 bytes).
    @inline(__always)
    public static func pack8Indices(_ indices: UnsafePointer<UInt16>, bits: Int, into dst: UnsafeMutablePointer<UInt8>) {
        precondition((10...12).contains(bits))
        var acc: UInt64 = 0
        var accBits = 0
        var outIdx = 0
        let mask: UInt64 = (1 << UInt64(bits)) - 1
        for g in 0..<8 {
            acc |= (UInt64(indices[g]) & mask) << UInt64(accBits)
            accBits += bits
            while accBits >= 8 {
                dst[outIdx] = UInt8(truncatingIfNeeded: acc)
                outIdx += 1
                acc >>= 8
                accBits -= 8
            }
        }
        if accBits > 0 {
            dst[outIdx] = UInt8(truncatingIfNeeded: acc)
        }
    }

    /// Generic little-endian `8 x indexBits` unpacker matching `pack8Indices`.
    @inline(__always)
    public static func unpack8Indices(_ src: UnsafePointer<UInt8>, bits: Int, into outIndices: UnsafeMutablePointer<UInt16>) {
        precondition((10...12).contains(bits))
        let mask: UInt32 = (1 << UInt32(bits)) - 1
        let totalBytes = (8 * bits + 7) / 8
        var buf = [UInt8](repeating: 0, count: totalBytes + 2)
        for i in 0..<totalBytes { buf[i] = src[i] }
        for g in 0..<8 {
            let bit = bits * g
            let byte = bit >> 3
            let sh = bit & 7
            let lo = UInt32(buf[byte])
            let mid = UInt32(buf[byte + 1])
            let hi = UInt32(buf[byte + 2])
            let v = (lo | (mid << 8) | (hi << 16)) >> UInt32(sh)
            outIndices[g] = UInt16(v & mask)
        }
    }

    /// Accumulates `s^2`-weighted 4D E2M1 tuple counts from one `835,584 B` MXFP4 expert record into `hist[65_536]`.
    public static func accumulateLayerHistogram(
        mxfp4Record: UnsafeBufferPointer<UInt8>,
        into hist: inout [Double]
    ) {
        precondition(mxfp4Record.count == V2Constants.mxfp4SliceBytes && hist.count == 65_536)
        let totalBlocks = Hobbit2D32Layout.w1BlockCount + Hobbit2D32Layout.w2BlockCount // 49,152 blocks * 17B = 835,584 B
        let base = mxfp4Record.baseAddress!
        for blk in 0..<totalBlocks {
            let off = blk * 17
            let s = Double(e8m0Scale(base[off + 16]))
            if s == 0 { continue }
            let w = s * s
            for g in 0..<8 {
                let b0 = base[off + 2 * g]
                let b1 = base[off + 2 * g + 1]
                let c0 = canonicalNibble(b0 & 0x0F)
                let c1 = canonicalNibble(b0 >> 4)
                let c2 = canonicalNibble(b1 & 0x0F)
                let c3 = canonicalNibble(b1 >> 4)
                let bin = (c0 << 12) | (c1 << 8) | (c2 << 4) | c3
                hist[bin] += w
            }
        }
    }

    /// Weighted 4D Lloyd-Max (`K = 1,024`, deterministic heavy-bin initialization, `iterations >= 12`),
    /// returning `(codebookFP16: [UInt16] (count 4,096 = 1,024 x half4), binToCentroid: [UInt16] (count 65,536))`.
    public static func trainLayerCodebook4D(
        histogram: [Double],
        iterations: Int = 12,
        centroidCount: Int = V2Constants.codebook4DCentroids
    ) -> (codebookFP16: [UInt16], binToCentroid: [UInt16]) {
        precondition(histogram.count == 65_536)
        precondition(centroidCount > 0 && centroidCount <= 65_536)
        let K = centroidCount
        let pts = Self.points4D

        // The initializer uses all 65,536 bins, including zero-weight bins.  Filtering to active
        // bins here and repeating the last active bin changes the codebook when a layer has fewer
        // than 1,024 active tuples; that is not the locked Lloyd-Max initialization.
        let initialOrder = (0..<65_536).sorted { lhs, rhs in
            if histogram[lhs] != histogram[rhs] { return histogram[lhs] > histogram[rhs] }
            return lhs < rhs
        }
        let activeOrder = initialOrder.filter { histogram[$0] > 0 }

        var centroids = [Float](repeating: 0, count: K * 4)
        for k in 0..<K {
            let srcBin = initialOrder[k]
            for d in 0..<4 {
                centroids[k * 4 + d] = pts[srcBin * 4 + d]
            }
        }

        if !activeOrder.isEmpty {
            var assign = [UInt16](repeating: 0, count: activeOrder.count)
            let workers = 8
            for _ in 0..<max(12, iterations) {
                let cSnap = centroids
                assign.withUnsafeMutableBufferPointer { aBuf in
                    let aSend = SendableMutPtr(ptr: aBuf.baseAddress!)
                    pts.withUnsafeBufferPointer { pBuf in
                        let pSend = SendableConstPtr(ptr: pBuf.baseAddress!)
                        cSnap.withUnsafeBufferPointer { cBuf in
                            let cSend = SendableConstPtr(ptr: cBuf.baseAddress!)
                            DispatchQueue.concurrentPerform(iterations: workers) { wk in
                                var idx = wk
                                while idx < activeOrder.count {
                                    let bin = activeOrder[idx]
                                    let p0 = pSend.ptr[bin * 4 + 0]
                                    let p1 = pSend.ptr[bin * 4 + 1]
                                    let p2 = pSend.ptr[bin * 4 + 2]
                                    let p3 = pSend.ptr[bin * 4 + 3]
                                    var bestK: UInt16 = 0
                                    var bestDist = Float.greatestFiniteMagnitude
                                    for k in 0..<K {
                                        let d0 = p0 - cSend.ptr[k * 4 + 0]
                                        let d1 = p1 - cSend.ptr[k * 4 + 1]
                                        let d2 = p2 - cSend.ptr[k * 4 + 2]
                                        let d3 = p3 - cSend.ptr[k * 4 + 3]
                                        let dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                                        if dist < bestDist {
                                            bestDist = dist
                                            bestK = UInt16(k)
                                        }
                                    }
                                    aSend.ptr[idx] = bestK
                                    idx += workers
                                }
                            }
                        }
                    }
                }

                var sums = [Double](repeating: 0, count: K * 4)
                var weights = [Double](repeating: 0, count: K)
                for (idx, bin) in activeOrder.enumerated() {
                    let k = Int(assign[idx])
                    let w = histogram[bin]
                    weights[k] += w
                    sums[k * 4 + 0] += w * Double(pts[bin * 4 + 0])
                    sums[k * 4 + 1] += w * Double(pts[bin * 4 + 1])
                    sums[k * 4 + 2] += w * Double(pts[bin * 4 + 2])
                    sums[k * 4 + 3] += w * Double(pts[bin * 4 + 3])
                }
                for k in 0..<K where weights[k] > 0 {
                    let inv = 1.0 / weights[k]
                    centroids[k * 4 + 0] = Float(sums[k * 4 + 0] * inv)
                    centroids[k * 4 + 1] = Float(sums[k * 4 + 1] * inv)
                    centroids[k * 4 + 2] = Float(sums[k * 4 + 2] * inv)
                    centroids[k * 4 + 3] = Float(sums[k * 4 + 3] * inv)
                }
            }
        }

        // Round centroids to Float16 first, then build exact 65,536 -> nearest rounded centroid lookup table!
        var codebookFP16 = [UInt16](repeating: 0, count: K * 4)
        var roundedF32 = [Float](repeating: 0, count: K * 4)
        for i in 0..<(K * 4) {
            let h = roundFP16(centroids[i])
            codebookFP16[i] = h.bitPattern
            roundedF32[i] = Float(h)
        }

        var binMap = [UInt16](repeating: 0, count: 65_536)
        binMap.withUnsafeMutableBufferPointer { mBuf in
            let mSend = SendableMutPtr(ptr: mBuf.baseAddress!)
            pts.withUnsafeBufferPointer { pBuf in
                let pSend = SendableConstPtr(ptr: pBuf.baseAddress!)
                roundedF32.withUnsafeBufferPointer { cBuf in
                    let cSend = SendableConstPtr(ptr: cBuf.baseAddress!)
                    DispatchQueue.concurrentPerform(iterations: 8) { wk in
                        var bin = wk
                        while bin < 65_536 {
                            let p0 = pSend.ptr[bin * 4 + 0]
                            let p1 = pSend.ptr[bin * 4 + 1]
                            let p2 = pSend.ptr[bin * 4 + 2]
                            let p3 = pSend.ptr[bin * 4 + 3]
                            var bestK: UInt16 = 0
                            var bestDist = Float.greatestFiniteMagnitude
                            for k in 0..<K {
                                let d0 = p0 - cSend.ptr[k * 4 + 0]
                                let d1 = p1 - cSend.ptr[k * 4 + 1]
                                let d2 = p2 - cSend.ptr[k * 4 + 2]
                                let d3 = p3 - cSend.ptr[k * 4 + 3]
                                let dist = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                                if dist < bestDist {
                                    bestDist = dist
                                    bestK = UInt16(k)
                                }
                            }
                            mSend.ptr[bin] = bestK
                            bin += 8
                        }
                    }
                }
            }
        }
        return (codebookFP16, binMap)
    }

    /// Encodes one `835,584 B` MXFP4 expert record into a locked `557,056 B` `HOBBIT-2D32` slice (`dst` must be zeroed or overwritten completely).
    public static func encodeExpertSlice(
        mxfp4Record: UnsafeBufferPointer<UInt8>,
        codebookFP16: UnsafeBufferPointer<UInt16>,
        binToCentroid: UnsafeBufferPointer<UInt16>,
        into dstSlice: UnsafeMutableBufferPointer<UInt8>,
        variant: HobbitVariantLayout = .d
    ) {
        let layout = variant
        precondition(mxfp4Record.count == V2Constants.mxfp4SliceBytes)
        precondition(codebookFP16.count == layout.centroidCount * 4)
        precondition(binToCentroid.count == 65_536)
        precondition(dstSlice.count == layout.sliceBytes)

        let dst = dstSlice.baseAddress!
        memset(dst, 0, layout.sliceBytes)

        let src = mxfp4Record.baseAddress!
        let cPtr = codebookFP16.baseAddress!
        let mPtr = binToCentroid.baseAddress!

        // Pre-widen rounded FP16 centroids to Float32 for fast inner loop
        var cF32 = [Float](repeating: 0, count: layout.centroidCount * 4)
        for i in 0..<cF32.count {
            cF32[i] = Float(Float16(bitPattern: cPtr[i]))
        }

        func encodeMatrix(
            srcByteStart: Int,
            rows: Int,
            cols: Int,
            outliersPerRow: Int,
            indicesDstOffset: Int,
            scalesDstOffset: Int,
            outliersDstOffset: Int,
            gainsDstOffset: Int
        ) {
            let blocksPerRow = cols / 32
            var rowTrue = [Float](repeating: 0, count: cols)
            var rowHat = [Float](repeating: 0, count: cols)
            var groupIdx = [UInt16](repeating: 0, count: 8)

            let indicesBase = dst.advanced(by: indicesDstOffset)
            let scalesBase = dst.advanced(by: scalesDstOffset)
            let outliersBase = UnsafeMutableRawPointer(dst.advanced(by: outliersDstOffset)).assumingMemoryBound(to: UInt16.self)
            let gainsBase = UnsafeMutableRawPointer(dst.advanced(by: gainsDstOffset)).assumingMemoryBound(to: UInt16.self)

            for r in 0..<rows {
                for b in 0..<blocksPerRow {
                    let blkIdx = r * blocksPerRow + b
                    let blkSrc = src.advanced(by: srcByteStart + blkIdx * 17)
                    let scaleByte = blkSrc[16]
                    scalesBase[blkIdx] = scaleByte
                    let s = e8m0Scale(scaleByte)

                    for g in 0..<8 {
                        let b0 = blkSrc[2 * g]
                        let b1 = blkSrc[2 * g + 1]
                        let n0 = Int(b0 & 0x0F)
                        let n1 = Int(b0 >> 4)
                        let n2 = Int(b1 & 0x0F)
                        let n3 = Int(b1 >> 4)

                        let col0 = b * 32 + g * 4
                        rowTrue[col0 + 0] = e2m1Table[n0] * s
                        rowTrue[col0 + 1] = e2m1Table[n1] * s
                        rowTrue[col0 + 2] = e2m1Table[n2] * s
                        rowTrue[col0 + 3] = e2m1Table[n3] * s

                        let bin = (canonicalNibble(UInt8(n0)) << 12)
                            | (canonicalNibble(UInt8(n1)) << 8)
                            | (canonicalNibble(UInt8(n2)) << 4)
                            | canonicalNibble(UInt8(n3))
                        let k = Int(mPtr[bin])
                        groupIdx[g] = UInt16(k)
                        rowHat[col0 + 0] = cF32[k * 4 + 0] * s
                        rowHat[col0 + 1] = cF32[k * 4 + 1] * s
                        rowHat[col0 + 2] = cF32[k * 4 + 2] * s
                        rowHat[col0 + 3] = cF32[k * 4 + 3] * s
                    }
                    groupIdx.withUnsafeBufferPointer { gBuf in
                        pack8Indices(gBuf.baseAddress!, bits: layout.indexBits, into: indicesBase.advanced(by: blkIdx * layout.packedBlockBytes))
                    }
                }

                // Fixed-stride per-row outliers (`1` for w1, `2` for w2): `{UInt16 col, Float16 delta}` (`4 B` each).
                // Select all positions against the same pre-outlier reconstruction, then apply the
                // corrections.  Applying the first correction before selecting the second changed
                // the measured Variant-D algorithm and could select a different second outlier.
                var chosenCols: [Int] = []
                chosenCols.reserveCapacity(outliersPerRow)
                for _ in 0..<outliersPerRow {
                    var bestCol = 0
                    var bestErr: Float = -1
                    for c in 0..<cols where !chosenCols.contains(c) {
                        let err = abs(rowTrue[c] - rowHat[c])
                        if err > bestErr {
                            bestErr = err
                            bestCol = c
                        }
                    }
                    chosenCols.append(bestCol)
                }
                for (oi, bestCol) in chosenCols.enumerated() {
                    let delta16 = roundFP16(rowTrue[bestCol] - rowHat[bestCol])
                    rowHat[bestCol] += Float(delta16)
                    let entryU16Off = (r * outliersPerRow + oi) * 2
                    outliersBase[entryU16Off + 0] = UInt16(bestCol).littleEndian
                    outliersBase[entryU16Off + 1] = delta16.bitPattern.littleEndian
                }

                // Row gain `gamma_r = ||w_r|| / max(||w_hat_r + delta_r||, 1e-12)` as Float16
                var normTrueSq: Float = 0
                var normHatSq: Float = 0
                for c in 0..<cols {
                    normTrueSq += rowTrue[c] * rowTrue[c]
                    normHatSq += rowHat[c] * rowHat[c]
                }
                let denom = max(sqrtf(normHatSq), 1e-12)
                let gain16 = normHatSq > 0 ? roundFP16(sqrtf(normTrueSq) / denom) : Float16(1.0)
                gainsBase[r] = gain16.bitPattern.littleEndian
            }
        }

        encodeMatrix(
            srcByteStart: 0,
            rows: Hobbit2D32Layout.w1Rows,
            cols: Hobbit2D32Layout.w1Cols,
            outliersPerRow: Hobbit2D32Layout.w1OutliersPerRow,
            indicesDstOffset: layout.w1IndicesOffset,
            scalesDstOffset: layout.w1ScalesOffset,
            outliersDstOffset: layout.w1OutliersOffset,
            gainsDstOffset: layout.w1GainsOffset
        )

        encodeMatrix(
            srcByteStart: 417_792,
            rows: Hobbit2D32Layout.w2Rows,
            cols: Hobbit2D32Layout.w2Cols,
            outliersPerRow: Hobbit2D32Layout.w2OutliersPerRow,
            indicesDstOffset: layout.w2IndicesOffset,
            scalesDstOffset: layout.w2ScalesOffset,
            outliersDstOffset: layout.w2OutliersOffset,
            gainsDstOffset: layout.w2GainsOffset
        )

        // Write `"HB2D"` header + IEEE CRC32 over `0 ..< headerOffset`
        let crc = HobbitVariantLayout.crc32(dst, count: layout.headerOffset)
        let hdrPtr = UnsafeMutableRawPointer(dst.advanced(by: layout.headerOffset)).assumingMemoryBound(to: UInt32.self)
        hdrPtr[0] = HobbitVariantLayout.magic.littleEndian
        hdrPtr[1] = HobbitVariantLayout.version.littleEndian
        hdrPtr[2] = crc.littleEndian
    }

    /// Reference CPU decoder matching the `V2-M0.2` / `V2-M2.2` Metal `HOBBIT-2D32` specification bit-for-bit.
    public static func decodeReference(
        slice: UnsafeBufferPointer<UInt8>,
        codebookFP16: UnsafeBufferPointer<UInt16>,
        verifyCRC: Bool = true,
        variant: HobbitVariantLayout = .d
    ) throws -> (w1: [Float], w2: [Float]) {
        let layout = variant
        guard slice.count == layout.sliceBytes else {
            throw NSError(domain: "Hobbit2D32Codec", code: 1, userInfo: [NSLocalizedDescriptionKey: "invalid slice size \(slice.count)"])
        }
        guard codebookFP16.count == layout.centroidCount * 4 else {
            throw NSError(domain: "Hobbit2D32Codec", code: 2, userInfo: [NSLocalizedDescriptionKey: "invalid codebook count \(codebookFP16.count)"])
        }
        let base = slice.baseAddress!
        let hdrPtr = UnsafeRawPointer(base.advanced(by: layout.headerOffset)).assumingMemoryBound(to: UInt32.self)
        let magic = UInt32(littleEndian: hdrPtr[0])
        let version = UInt32(littleEndian: hdrPtr[1])
        let expectedCRC = UInt32(littleEndian: hdrPtr[2])
        guard magic == HobbitVariantLayout.magic, version == HobbitVariantLayout.version else {
            throw NSError(domain: "Hobbit2D32Codec", code: 3, userInfo: [NSLocalizedDescriptionKey: "invalid HB2D header magic/version"])
        }
        if verifyCRC {
            let actualCRC = HobbitVariantLayout.crc32(base, count: layout.headerOffset)
            guard actualCRC == expectedCRC else {
                throw NSError(domain: "Hobbit2D32Codec", code: 4, userInfo: [NSLocalizedDescriptionKey: "HB2D CRC32 mismatch"])
            }
        }

        let cPtr = codebookFP16.baseAddress!
        var cF32 = [Float](repeating: 0, count: layout.centroidCount * 4)
        for i in 0..<cF32.count {
            cF32[i] = Float(Float16(bitPattern: UInt16(littleEndian: cPtr[i])))
            guard cF32[i].isFinite else {
                throw NSError(
                    domain: "Hobbit2D32Codec",
                    code: 10,
                    userInfo: [NSLocalizedDescriptionKey: "non-finite codebook centroid at \(i)"]
                )
            }
        }

        func decodeMatrix(
            rows: Int,
            cols: Int,
            outliersPerRow: Int,
            indicesOffset: Int,
            scalesOffset: Int,
            outliersOffset: Int,
            gainsOffset: Int
        ) throws -> [Float] {
            let blocksPerRow = cols / 32
            var out = [Float](repeating: 0, count: rows * cols)
            var unpacked = [UInt16](repeating: 0, count: 8)
            let indicesBase = base.advanced(by: indicesOffset)
            let scalesBase = base.advanced(by: scalesOffset)
            let outliersBase = UnsafeRawPointer(base.advanced(by: outliersOffset)).assumingMemoryBound(to: UInt16.self)
            let gainsBase = UnsafeRawPointer(base.advanced(by: gainsOffset)).assumingMemoryBound(to: UInt16.self)

            for r in 0..<rows {
                let rowStart = r * cols
                for b in 0..<blocksPerRow {
                    let blkIdx = r * blocksPerRow + b
                    let s = e8m0Scale(scalesBase[blkIdx])
                    guard s.isFinite else {
                        throw NSError(
                            domain: "Hobbit2D32Codec",
                            code: 5,
                            userInfo: [NSLocalizedDescriptionKey: "non-finite E8M0 scale in row \(r) block \(b)"]
                        )
                    }
                    unpacked.withUnsafeMutableBufferPointer { uBuf in
                        unpack8Indices(indicesBase.advanced(by: blkIdx * layout.packedBlockBytes), bits: layout.indexBits, into: uBuf.baseAddress!)
                    }
                    for g in 0..<8 {
                        let k = Int(unpacked[g])
                        let dstCol = rowStart + b * 32 + g * 4
                        out[dstCol + 0] = cF32[k * 4 + 0] * s
                        out[dstCol + 1] = cF32[k * 4 + 1] * s
                        out[dstCol + 2] = cF32[k * 4 + 2] * s
                        out[dstCol + 3] = cF32[k * 4 + 3] * s
                    }
                }
                var seenOutlierCols = Set<Int>()
                for oi in 0..<outliersPerRow {
                    let entryU16Off = (r * outliersPerRow + oi) * 2
                    let col = Int(UInt16(littleEndian: outliersBase[entryU16Off + 0]))
                    let delta = Float(Float16(bitPattern: UInt16(littleEndian: outliersBase[entryU16Off + 1])))
                    guard col >= 0 && col < cols else {
                        throw NSError(
                            domain: "Hobbit2D32Codec",
                            code: 6,
                            userInfo: [NSLocalizedDescriptionKey: "outlier column \(col) outside 0..<\(cols)"]
                        )
                    }
                    guard !seenOutlierCols.contains(col) else {
                        throw NSError(
                            domain: "Hobbit2D32Codec",
                            code: 7,
                            userInfo: [NSLocalizedDescriptionKey: "duplicate outlier column \(col) in row \(r)"]
                        )
                    }
                    guard delta.isFinite else {
                        throw NSError(
                            domain: "Hobbit2D32Codec",
                            code: 8,
                            userInfo: [NSLocalizedDescriptionKey: "non-finite outlier delta in row \(r)"]
                        )
                    }
                    seenOutlierCols.insert(col)
                    out[rowStart + col] += delta
                }
                let gain = Float(Float16(bitPattern: UInt16(littleEndian: gainsBase[r])))
                guard gain.isFinite else {
                    throw NSError(
                        domain: "Hobbit2D32Codec",
                        code: 9,
                        userInfo: [NSLocalizedDescriptionKey: "non-finite row gain in row \(r)"]
                    )
                }
                for c in 0..<cols {
                    out[rowStart + c] *= gain
                }
            }
            return out
        }

        let w1 = try decodeMatrix(
            rows: Hobbit2D32Layout.w1Rows,
            cols: Hobbit2D32Layout.w1Cols,
            outliersPerRow: Hobbit2D32Layout.w1OutliersPerRow,
            indicesOffset: layout.w1IndicesOffset,
            scalesOffset: layout.w1ScalesOffset,
            outliersOffset: layout.w1OutliersOffset,
            gainsOffset: layout.w1GainsOffset
        )
        let w2 = try decodeMatrix(
            rows: Hobbit2D32Layout.w2Rows,
            cols: Hobbit2D32Layout.w2Cols,
            outliersPerRow: Hobbit2D32Layout.w2OutliersPerRow,
            indicesOffset: layout.w2IndicesOffset,
            scalesOffset: layout.w2ScalesOffset,
            outliersOffset: layout.w2OutliersOffset,
            gainsOffset: layout.w2GainsOffset
        )
        return (w1, w2)
    }
}
