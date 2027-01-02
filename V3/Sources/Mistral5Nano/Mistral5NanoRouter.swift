import Darwin
import Foundation
import Metal
import MetalBackend
import Package
import TB4NetC

public struct Mistral5NanoRouterResult: Equatable, Sendable {
    public let expertIDs: [Int]
    public let weights: [Float]

    public init(expertIDs: [Int], weights: [Float]) {
        self.expertIDs = expertIDs
        self.weights = weights
    }
}

public enum Mistral5NanoRouterCPU {
    /// Zero-allocation C99 `-O2` 512-bit (`8 x UInt64`) stack bitset union (`V3-IDEA-69`),
    /// writing unique ascending LBA-sorted expert IDs in `0..<512` directly into `uniqueSortedOut`
    /// and returning the unique count (`0..512`).
    @inline(__always)
    public static func unionSorted512FromPointer(
        expertIDsPtr: UnsafePointer<Int32>,
        count: Int,
        uniqueSortedOut: UnsafeMutablePointer<Int32>
    ) -> Int {
        guard count > 0 else { return 0 }
        return Int(
            ttdd_router_union_bitset512(
                expertIDsPtr,
                Int32(clamping: count),
                uniqueSortedOut
            )
        )
    }

    /// Deduplicates and ascending-sorts (`0..<512`) all routed expert IDs across `routings`
    /// using the C99 8-word stack bitset (`ttdd_router_union_bitset512`, zero `Set<Int>` hashing!).
    public static func unionSorted512(_ routings: [Mistral5NanoRouterResult]) -> [Int] {
        if routings.isEmpty { return [] }
        if !useC99Kernels {
            var set = Set<Int>()
            for r in routings {
                for eid in r.expertIDs where eid >= 0 && eid < 512 { set.insert(eid) }
            }
            return set.sorted()
        }
        var total = 0
        for r in routings { total += r.expertIDs.count }
        guard total > 0 else { return [] }
        return withUnsafeTemporaryAllocation(of: Int32.self, capacity: total + 512) { scratch in
            guard let base = scratch.baseAddress else { return [] }
            let flatIn = base
            let sortedOut = base.advanced(by: total)
            var cursor = 0
            for r in routings {
                for eid in r.expertIDs {
                    flatIn[cursor] = Int32(clamping: eid)
                    cursor += 1
                }
            }
            let uniqueCount = Int(
                ttdd_router_union_bitset512(
                    UnsafePointer(flatIn),
                    Int32(clamping: cursor),
                    sortedOut
                )
            )
            var out = [Int](repeating: 0, count: uniqueCount)
            for i in 0..<uniqueCount {
                out[i] = Int(sortedOut[i])
            }
            return out
        }
    }

    /// Deduplicates and ascending-sorts (`0..<512`) an `[Int]` expert ID array via `ttdd_router_union_bitset512`.
    public static func unionSorted512(_ expertIDs: [Int]) -> [Int] {
        guard !expertIDs.isEmpty else { return [] }
        if !useC99Kernels {
            var set = Set<Int>()
            for eid in expertIDs where eid >= 0 && eid < 512 { set.insert(eid) }
            return set.sorted()
        }
        return withUnsafeTemporaryAllocation(of: Int32.self, capacity: expertIDs.count + 512) { scratch in
            guard let base = scratch.baseAddress else { return [] }
            let flatIn = base
            let sortedOut = base.advanced(by: expertIDs.count)
            for i in 0..<expertIDs.count {
                flatIn[i] = Int32(clamping: expertIDs[i])
            }
            let uniqueCount = Int(
                ttdd_router_union_bitset512(
                    UnsafePointer(flatIn),
                    Int32(clamping: expertIDs.count),
                    sortedOut
                )
            )
            var out = [Int](repeating: 0, count: uniqueCount)
            for i in 0..<uniqueCount {
                out[i] = Int(sortedOut[i])
            }
            return out
        }
    }

    /// Zero-Set C99 bitset helper for `V`-position speculative verification (`V3-IDEA-69`):
    /// Splits `routings` into ascending LBA-sorted `guaranteed` (`routings[0].expertIDs`) and
    /// `specOnly` (`union(routings[1..<V]) \ guaranteed`) without any `Set<Int>` allocation or hashing!
    public static func splitSpeculativeVerifySorted512(
        _ routings: [Mistral5NanoRouterResult]
    ) -> (guaranteed: [Int], specOnly: [Int]) {
        guard let first = routings.first else { return ([], []) }
        if !useC99Kernels {
            let gSet = Set(first.expertIDs.filter { $0 >= 0 && $0 < 512 })
            let guaranteed = gSet.sorted()
            guard routings.count > 1 else { return (guaranteed, []) }
            var sSet = Set<Int>()
            for rIdx in 1..<routings.count {
                for eid in routings[rIdx].expertIDs where eid >= 0 && eid < 512 && !gSet.contains(eid) {
                    sSet.insert(eid)
                }
            }
            return (guaranteed, sSet.sorted())
        }
        let guaranteed = unionSorted512(first.expertIDs)
        guard routings.count > 1 else { return (guaranteed, []) }
        var specMask: (UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0, 0, 0, 0, 0)
        withUnsafeMutablePointer(to: &specMask) { tuplePtr in
            let words = UnsafeMutableRawPointer(tuplePtr).assumingMemoryBound(to: UInt64.self)
            for rIdx in 1..<routings.count {
                for eid in routings[rIdx].expertIDs where eid >= 0 && eid < 512 {
                    words[eid >> 6] |= (UInt64(1) << UInt64(eid & 63))
                }
            }
            for eid in guaranteed where eid >= 0 && eid < 512 {
                words[eid >> 6] &= ~(UInt64(1) << UInt64(eid & 63))
            }
        }
        var specOut: [Int] = []
        specOut.reserveCapacity(min(512, (routings.count - 1) * 10))
        withUnsafePointer(to: &specMask) { tuplePtr in
            let words = UnsafeRawPointer(tuplePtr).assumingMemoryBound(to: UInt64.self)
            for w in 0..<8 {
                var bits = words[w]
                let base = w << 6
                while bits != 0 {
                    let tz = bits.trailingZeroBitCount
                    specOut.append(base + tz)
                    bits &= (bits &- 1)
                }
            }
        }
        return (guaranteed, specOut)
    }

    /// Zero-allocation C `getenv` check (`< 15 ns`, `0` heap dictionary allocations vs `ProcessInfo.processInfo.environment`).
    @inline(__always)
    public static var useC99Kernels: Bool {
        guard let raw = Darwin.getenv("TTDD_NANO_C99_KERNELS") else { return true }
        return !(raw[0] == 0x30 && raw[1] == 0)
    }

    public static func route(
        logits: [Float], biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        if useC99Kernels {
            return try logits.withUnsafeBufferPointer { lBuf in
                guard let lPtr = lBuf.baseAddress else {
                    throw Mistral5NanoMetalError.invalidBuffer("empty router logits")
                }
                return try routeFromPointer(logitsPtr: lPtr, biases: biases)
            }
        }
        return try routeSwiftReference(logits: logits, biases: biases)
    }

    /// Pure Swift reference implementation retained for `TTDD_NANO_C99_KERNELS=0` ABBA toggle & 0-ULP parity tests.
    public static func routeSwiftReference(
        logits: [Float], biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        var scores = [Float](repeating: 0, count: expertCount)
        var keys = [Float](repeating: 0, count: expertCount)
        for expert in 0..<expertCount {
            let score = sigmoid(logits[expert])
            scores[expert] = score
            var key = score + biases[expert]
            if key.isNaN { key = .infinity }
            keys[expert] = key
        }
        var selected = [Bool](repeating: false, count: expertCount)
        var ids: [Int] = []
        var rawWeights: [Float] = []
        ids.reserveCapacity(topK)
        rawWeights.reserveCapacity(topK)
        for _ in 0..<topK {
            var bestIndex = -1
            var bestKey = -Float.infinity
            for expert in 0..<expertCount where !selected[expert] {
                let key = keys[expert]
                if bestIndex < 0
                    || key > bestKey
                    || (key == bestKey && expert < bestIndex)
                {
                    bestIndex = expert
                    bestKey = key
                }
            }
            guard bestIndex >= 0 else {
                throw Mistral5NanoMetalError.invalidBuffer("router could not select top-k")
            }
            selected[bestIndex] = true
            ids.append(bestIndex)
            rawWeights.append(scores[bestIndex])
        }
        let sum = rawWeights.reduce(0, +)
        let weights = rawWeights.map {
            $0 / sum * Float(Mistral5NanoModelGeometry.routedScale)
        }
        return Mistral5NanoRouterResult(expertIDs: ids, weights: weights)
    }

    public static func sigmoid(_ value: Float) -> Float {
        1.0 / (1.0 + exp(-value))
    }

    /// Safe Swift 6.4.4 `Span<Float>` router overload (leveraging 6.4.4's `Span` optimizer correctness fixes
    /// for bounds-checked zero-copy buffer views without `UnsafePointer` or heap allocations).
    public static func route(
        logits: Span<Float>,
        biases: Span<Float>
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        return try logits.withUnsafeBufferPointer { lBuf in
            try biases.withUnsafeBufferPointer { bBuf in
                guard let lPtr = lBuf.baseAddress, let bPtr = bBuf.baseAddress else {
                    throw Mistral5NanoMetalError.invalidBuffer("empty router span")
                }
                return try routeFromRawPointers(logitsPtr: lPtr, biasesPtr: bPtr)
            }
        }
    }

    /// Selects top-`K` (`1 <= topKLimit <= 10`, optionally stopping early once `rawSum / totalSelectedSum >= cumulativeMassCap`)
    /// from `logitsPtr` + `biases`. At the `0%` lossless default (`topKLimit == 10, cumulativeMassCap >= 1.0`), executes the
    /// exact bit-identical 10-expert path with zero extra operations.
    public static func routeFromPointer(
        logitsPtr: UnsafePointer<Float>,
        biases: [Float],
        topKLimit: Int = Mistral5NanoModelGeometry.topKExperts,
        cumulativeMassCap: Float = 1.0
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        guard biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer("router expects \(expertCount) biases")
        }
        if useC99Kernels {
            return try biases.withUnsafeBufferPointer { bBuf in
                guard let bPtr = bBuf.baseAddress else {
                    throw Mistral5NanoMetalError.invalidBuffer("empty router biases")
                }
                let capK = min(Mistral5NanoModelGeometry.topKExperts, max(1, topKLimit))
                // At 0% lossless default (`activeExperts == 10 && cumulativeMassCap >= 0.9999`),
                // check `TTDD_NANO_USE_TOPK10_DIRECT` or run `ttdd_nano_router_route512` (which matches
                // `sum > 0` division without `1e-20` floor + exact NaN->+inf tie-breaking at 0.0-ULP!):
                var cIDs: (
                    Int32, Int32, Int32, Int32, Int32,
                    Int32, Int32, Int32, Int32, Int32
                ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                var cWeights: (
                    Float, Float, Float, Float, Float,
                    Float, Float, Float, Float, Float
                ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
                let keptCount = withUnsafeMutablePointer(to: &cIDs) { idTup in
                    withUnsafeMutablePointer(to: &cWeights) { wtTup in
                        let idBase = UnsafeMutableRawPointer(idTup).assumingMemoryBound(to: Int32.self)
                        let wtBase = UnsafeMutableRawPointer(wtTup).assumingMemoryBound(to: Float.self)
                        return Int(
                            ttdd_nano_router_route512(
                                logitsPtr,
                                bPtr,
                                Int32(capK),
                                cumulativeMassCap,
                                idBase,
                                wtBase
                            )
                        )
                    }
                }
                guard keptCount > 0 else {
                    throw Mistral5NanoMetalError.invalidBuffer("router could not select top-k")
                }
                var outIDs = [Int](repeating: 0, count: keptCount)
                var outWts = [Float](repeating: 0, count: keptCount)
                withUnsafePointer(to: &cIDs) { idTup in
                    withUnsafePointer(to: &cWeights) { wtTup in
                        let idBase = UnsafeRawPointer(idTup).assumingMemoryBound(to: Int32.self)
                        let wtBase = UnsafeRawPointer(wtTup).assumingMemoryBound(to: Float.self)
                        for i in 0..<keptCount {
                            outIDs[i] = Int(idBase[i])
                            outWts[i] = wtBase[i]
                        }
                    }
                }
                return Mistral5NanoRouterResult(expertIDs: outIDs, weights: outWts)
            }
        }
        return try routeFromPointerSwiftReference(
            logitsPtr: logitsPtr,
            biases: biases,
            topKLimit: topKLimit,
            cumulativeMassCap: cumulativeMassCap
        )
    }

    public static func routeFromPointerSwiftReference(
        logitsPtr: UnsafePointer<Float>,
        biases: [Float],
        topKLimit: Int = Mistral5NanoModelGeometry.topKExperts,
        cumulativeMassCap: Float = 1.0
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        guard biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer("router expects \(expertCount) biases")
        }
        return try biases.withUnsafeBufferPointer { bBuf in
            guard let bPtr = bBuf.baseAddress else {
                throw Mistral5NanoMetalError.invalidBuffer("empty router biases")
            }
            let full = try routeFromRawPointers(logitsPtr: logitsPtr, biasesPtr: bPtr)
            let capK = min(Mistral5NanoModelGeometry.topKExperts, max(1, topKLimit))
            if capK >= Mistral5NanoModelGeometry.topKExperts && cumulativeMassCap >= 0.9999 {
                return full
            }
            let fullTotal = full.weights.reduce(0, +)
            var keptCount = 1
            if capK > 1 && fullTotal > 0 {
                var acc = full.weights[0]
                while keptCount < capK && (acc / fullTotal) < cumulativeMassCap {
                    acc += full.weights[keptCount]
                    keptCount += 1
                }
            }
            let subIDs = Array(full.expertIDs.prefix(keptCount))
            var subWeights = Array(full.weights.prefix(keptCount))
            let subSum = subWeights.reduce(0, +)
            if subSum > 0 {
                let scale = Float(Mistral5NanoModelGeometry.routedScale) / subSum
                for idx in 0..<subWeights.count {
                    subWeights[idx] *= scale
                }
            }
            return Mistral5NanoRouterResult(expertIDs: subIDs, weights: subWeights)
        }
    }

    private static func routeFromRawPointers(
        logitsPtr: UnsafePointer<Float>,
        biasesPtr: UnsafePointer<Float>
    ) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let topK = Mistral5NanoModelGeometry.topKExperts
        return try withUnsafeTemporaryAllocation(of: Float.self, capacity: expertCount * 2) { tmp in
            guard let base = tmp.baseAddress else {
                throw Mistral5NanoMetalError.invalidBuffer("router scratch failed")
            }
            let scores = base
            let keys = base.advanced(by: expertCount)
            for e in 0..<expertCount {
                let s = 1.0 / (1.0 + exp(-logitsPtr[e]))
                scores[e] = s
                var k = s + biasesPtr[e]
                if k.isNaN { k = .infinity }
                keys[e] = k
            }
            var ids = [Int](repeating: 0, count: topK)
            var weights = [Float](repeating: 0, count: topK)
            var sum: Float = 0
            for k in 0..<topK {
                var bestIndex = -1
                var bestKey = -Float.infinity
                for e in 0..<expertCount {
                    let key = keys[e]
                    if bestIndex < 0 || key > bestKey || (key == bestKey && e < bestIndex) {
                        bestIndex = e
                        bestKey = key
                    }
                }
                guard bestIndex >= 0 else {
                    throw Mistral5NanoMetalError.invalidBuffer("router could not select top-k")
                }
                ids[k] = bestIndex
                let rawW = scores[bestIndex]
                weights[k] = rawW
                sum += rawW
                keys[bestIndex] = -.infinity // mark selected (keys are finite or +inf before selection)
            }
            let scale = Float(Mistral5NanoModelGeometry.routedScale)
            for k in 0..<topK {
                weights[k] = (weights[k] / sum) * scale
            }
            return Mistral5NanoRouterResult(expertIDs: ids, weights: weights)
        }
    }

    /// Selects the top-`count` (`<= 32`) candidate expert IDs in rank order from `logitsPtr` + `biases`
    /// without allocating intermediate score/selection heap arrays (used for speculative L2 + NVMe staging).
    public static func topCandidateIDsFromPointer(
        logitsPtr: UnsafePointer<Float>,
        biases: [Float],
        count: Int
    ) -> [Int] {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let target = min(max(0, count), expertCount)
        guard target > 0, biases.count == expertCount else { return [] }
        if useC99Kernels {
            return biases.withUnsafeBufferPointer { bBuf in
                guard let bPtr = bBuf.baseAddress else { return [] }
                return withUnsafeTemporaryAllocation(of: Int32.self, capacity: target) { tmp in
                    guard let outBase = tmp.baseAddress else { return [] }
                    let n = Int(
                        ttdd_nano_router_top_candidates512(
                            logitsPtr,
                            bPtr,
                            Int32(target),
                            outBase
                        )
                    )
                    var res = [Int](repeating: 0, count: n)
                    for i in 0..<n { res[i] = Int(outBase[i]) }
                    return res
                }
            }
        }
        return topCandidateIDsFromPointerSwiftReference(
            logitsPtr: logitsPtr,
            biases: biases,
            count: count
        )
    }

    public static func topCandidateIDsFromPointerSwiftReference(
        logitsPtr: UnsafePointer<Float>,
        biases: [Float],
        count: Int
    ) -> [Int] {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let target = min(max(0, count), expertCount)
        guard target > 0, biases.count == expertCount else { return [] }
        return withUnsafeTemporaryAllocation(of: Float.self, capacity: expertCount) { keys in
            guard let kPtr = keys.baseAddress else { return [] }
            biases.withUnsafeBufferPointer { bBuf in
                guard let bPtr = bBuf.baseAddress else { return }
                for e in 0..<expertCount {
                    let s = 1.0 / (1.0 + exp(-logitsPtr[e]))
                    var k = s + bPtr[e]
                    if k.isNaN { k = .infinity }
                    kPtr[e] = k
                }
            }
            var out = [Int](repeating: 0, count: target)
            for k in 0..<target {
                var bestIndex = 0
                var bestKey = kPtr[0]
                for e in 1..<expertCount {
                    let v = kPtr[e]
                    if v > bestKey {
                        bestIndex = e
                        bestKey = v
                    }
                }
                out[k] = bestIndex
                kPtr[bestIndex] = -.infinity
            }
            return out
        }
    }
}

public final class Mistral5NanoRouterKernel {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        let device = resolved.device
        let queue = resolved.commandQueue
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        guard let function = library.makeFunction(name: "router_topk_score_bias") else {
            throw Mistral5NanoMetalError.missingFunction("router_topk_score_bias")
        }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)
    }

    public func route(logits: [Float], biases: [Float]) throws -> Mistral5NanoRouterResult {
        let expertCount = Mistral5NanoModelGeometry.routedExperts
        let topK = Mistral5NanoModelGeometry.topKExperts
        guard logits.count == expertCount, biases.count == expertCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router expects \(expertCount) logits and biases")
        }
        let logitsBuffer = try makeBuffer(logits)
        let biasesBuffer = try makeBuffer(biases)
        guard let idsBuffer = device.makeBuffer(
            length: topK * MemoryLayout<Int32>.stride, options: .storageModeShared),
            let weightsBuffer = device.makeBuffer(
                length: topK * MemoryLayout<Float>.stride, options: .storageModeShared),
            let command = queue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate router buffers")
        }
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(logitsBuffer, offset: 0, index: 0)
        encoder.setBuffer(biasesBuffer, offset: 0, index: 1)
        encoder.setBuffer(idsBuffer, offset: 0, index: 2)
        encoder.setBuffer(weightsBuffer, offset: 0, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "router command failed")
        }
        let idsPointer = idsBuffer.contents().bindMemory(to: Int32.self, capacity: topK)
        let weightsPointer = weightsBuffer.contents().bindMemory(to: Float.self, capacity: topK)
        return Mistral5NanoRouterResult(
            expertIDs: (0..<topK).map { Int(idsPointer[$0]) },
            weights: (0..<topK).map { weightsPointer[$0] })
    }

    private func makeBuffer(_ values: [Float]) throws -> MTLBuffer {
        try values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress,
                let buf = device.makeBuffer(
                    bytes: base, length: raw.count, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer("cannot allocate router input buffer")
            }
            return buf
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float router_sigmoid(float x) {
            return 1.0f / (1.0f + exp(-x));
        }

        kernel void router_topk_score_bias(
            device const float* logits [[buffer(0)]],
            device const float* biases [[buffer(1)]],
            device int* ids [[buffer(2)]],
            device float* weights [[buffer(3)]],
            uint token [[thread_position_in_grid]])
        {
            if (token != 0u) return;
            float scores[512];
            int selected[512];
            for (uint e = 0u; e < 512u; ++e) {
                scores[e] = router_sigmoid(logits[e]);
                selected[e] = 0;
            }
            float rawWeights[10];
            for (uint k = 0u; k < 10u; ++k) {
                int best = -1;
                float bestKey = -INFINITY;
                for (int e = 0; e < 512; ++e) {
                    if (selected[e] != 0) continue;
                    float key = scores[e] + biases[e];
                    if (isnan(key)) key = INFINITY;
                    if (best < 0 || key > bestKey || (key == bestKey && e < best)) {
                        best = e;
                        bestKey = key;
                    }
                }
                selected[best] = 1;
                ids[k] = best;
                rawWeights[k] = scores[best];
            }
            float sum = 0.0f;
            for (uint k = 0u; k < 10u; ++k) sum += rawWeights[k];
            for (uint k = 0u; k < 10u; ++k) {
                weights[k] = rawWeights[k] / sum * 3.16f;
            }
        }
        """
}
