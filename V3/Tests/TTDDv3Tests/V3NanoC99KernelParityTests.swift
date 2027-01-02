import Darwin
import Foundation
import Metal
import Mistral5Nano
import XCTest

final class V3NanoC99KernelParityTests: XCTestCase {
    private func withEnv<T>(_ overrides: [String: String?], _ body: () throws -> T) rethrows -> T {
        var previous: [String: String?] = [:]
        for (k, v) in overrides {
            previous[k] = ProcessInfo.processInfo.environment[k]
            if let v {
                setenv(k, v, 1)
            } else {
                unsetenv(k)
            }
        }
        defer {
            for (k, old) in previous {
                if let old {
                    setenv(k, old, 1)
                } else {
                    unsetenv(k)
                }
            }
        }
        return try body()
    }

    private static func f32ToBF16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16(truncatingIfNeeded: (bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    func testC99RouterZeroULPParityAcross1000RandomAndTieInputs() throws {
        var rng = NanoSplitMix64(seed: 0x2027_0102_C990_0001)
        let topKChoices = [10, 9, 8, 7, 6, 5, 4, 1]
        let massChoices: [Float] = [1.0, 0.965, 0.93, 0.90, 0.87, 0.83, 0.65]

        for trial in 0..<1_000 {
            var logits = [Float](repeating: 0, count: 512)
            var biases = [Float](repeating: 0, count: 512)
            for e in 0..<512 {
                if trial == 0 && e % 37 == 0 {
                    // Explicit tie-break & NaN edge cases on trial 0
                    logits[e] = 1.5
                    biases[e] = 0.25
                } else if trial == 1 && e == 17 {
                    logits[e] = .nan
                    biases[e] = 0.1
                } else {
                    logits[e] = Float(rng.nextUnit() * 12.0 - 6.0)
                    biases[e] = Float(rng.nextUnit() * 0.5 - 0.25)
                }
            }
            let topKLimit = topKChoices[trial % topKChoices.count]
            let massCap = (topKLimit == 10 && trial % 3 == 0)
                ? 1.0
                : massChoices[trial % massChoices.count]

            try logits.withUnsafeBufferPointer { lBuf in
                guard let lPtr = lBuf.baseAddress else { return }
                let swiftRef = try Mistral5NanoRouterCPU.routeFromPointerSwiftReference(
                    logitsPtr: lPtr,
                    biases: biases,
                    topKLimit: topKLimit,
                    cumulativeMassCap: massCap
                )
                let c99Res = try withEnv(["TTDD_NANO_C99_KERNELS": "1"]) {
                    try Mistral5NanoRouterCPU.routeFromPointer(
                        logitsPtr: lPtr,
                        biases: biases,
                        topKLimit: topKLimit,
                        cumulativeMassCap: massCap
                    )
                }
                XCTAssertEqual(
                    c99Res.expertIDs, swiftRef.expertIDs,
                    "Router expertIDs mismatch at trial \(trial) (topK=\(topKLimit), mass=\(massCap))"
                )
                XCTAssertEqual(c99Res.weights.count, swiftRef.weights.count)
                for i in 0..<swiftRef.weights.count {
                    XCTAssertEqual(
                        c99Res.weights[i].bitPattern,
                        swiftRef.weights[i].bitPattern,
                        "Router weight ULP mismatch at trial \(trial), slot \(i)"
                    )
                }

                // Also verify `topCandidateIDsFromPointer` (`count = 16`):
                let refCands = Mistral5NanoRouterCPU.topCandidateIDsFromPointerSwiftReference(
                    logitsPtr: lPtr,
                    biases: biases,
                    count: 16
                )
                let c99Cands = withEnv(["TTDD_NANO_C99_KERNELS": "1"]) {
                    Mistral5NanoRouterCPU.topCandidateIDsFromPointer(
                        logitsPtr: lPtr,
                        biases: biases,
                        count: 16
                    )
                }
                XCTAssertEqual(c99Cands, refCands, "topCandidateIDs mismatch at trial \(trial)")
            }
        }
    }

    func testBitset512UnionAscendingLBAParityOver500MultiTokenBatches() {
        var rng = NanoSplitMix64(seed: 0x5120_BEEF_CAFE_0069)
        for batch in 0..<500 {
            let tokenCount = 1 + (batch % 32)
            var routings: [Mistral5NanoRouterResult] = []
            var allValidSet = Set<Int>()
            var flatIDs: [Int] = []
            for _ in 0..<tokenCount {
                var ids: [Int] = []
                for _ in 0..<10 {
                    let eid = Int(rng.next() % 512)
                    ids.append(eid)
                    allValidSet.insert(eid)
                    flatIDs.append(eid)
                }
                routings.append(Mistral5NanoRouterResult(expertIDs: ids, weights: [Float](repeating: 0.1, count: 10)))
            }
            let expected = allValidSet.sorted()
            let gotRoutings = Mistral5NanoRouterCPU.unionSorted512(routings)
            let gotFlat = Mistral5NanoRouterCPU.unionSorted512(flatIDs)
            XCTAssertEqual(gotRoutings, expected, "Bitset512 routing union mismatch on batch \(batch)")
            XCTAssertEqual(gotFlat, expected, "Bitset512 flat union mismatch on batch \(batch)")
        }

        // Verify out-of-range IDs (`< 0` or `>= 512`) are safely ignored without out-of-bounds memory writes:
        let edge = Mistral5NanoRouterCPU.unionSorted512([-7, 511, 0, 512, 256, 0, 511, 9999])
        XCTAssertEqual(edge, [0, 256, 511])
    }

    func testAMXSpeculativeRouterNEONWideReadAndGateParity() {
        let hidden = 3_072
        let experts = 512
        var rng = NanoSplitMix64(seed: 0xA380_2027_7777_1234)

        var wide = [UInt16](repeating: 0, count: 3 * hidden)
        var readLogit = [UInt16](repeating: 0, count: 3)
        var normWeight = [UInt16](repeating: 0, count: hidden)
        var gateWeight = [UInt16](repeating: 0, count: experts * hidden)
        var biases = [Float](repeating: 0, count: experts)

        for i in 0..<wide.count {
            wide[i] = Self.f32ToBF16(Float(rng.nextUnit() * 4.0 - 2.0))
        }
        for i in 0..<3 {
            readLogit[i] = Self.f32ToBF16(Float(rng.nextUnit() * 2.0 - 1.0))
        }
        for i in 0..<hidden {
            normWeight[i] = Self.f32ToBF16(Float(0.5 + rng.nextUnit()))
        }
        for i in 0..<gateWeight.count {
            gateWeight[i] = Self.f32ToBF16(Float(rng.nextUnit() * 1.0 - 0.5))
        }
        for i in 0..<experts {
            biases[i] = Float(rng.nextUnit() * 0.2 - 0.1)
        }

        var refNormed = [Float](repeating: 0, count: hidden)
        var candNormed = [Float](repeating: 0, count: hidden)
        var rowScratch = [Float](repeating: 0, count: hidden)
        var refLogits = [Float](repeating: 0, count: experts)
        var candLogits = [Float](repeating: 0, count: experts)

        NanoAMXSpeculativeRouter.computeRouterLogitsSwiftReferenceForTest(
            wideStreamsBF16: wide,
            readLogitBF16: readLogit,
            normWeightBF16: normWeight,
            gateWeightBF16: gateWeight,
            eps: 1e-5,
            normedScratch: &refNormed,
            rowScratch: &rowScratch,
            logitsOut: &refLogits
        )

        withEnv(["TTDD_NANO_C99_KERNELS": "1"]) {
            NanoAMXSpeculativeRouter.computeRouterLogitsForTest(
                wideStreamsBF16: wide,
                readLogitBF16: readLogit,
                normWeightBF16: normWeight,
                gateWeightBF16: gateWeight,
                eps: 1e-5,
                normedScratch: &candNormed,
                rowScratch: &rowScratch,
                logitsOut: &candLogits
            )
        }

        for col in 0..<hidden {
            XCTAssertEqual(
                candNormed[col].bitPattern, refNormed[col].bitPattern,
                "WideReadNorm BF16->FP32 mismatch at col \(col)"
            )
        }
        for row in 0..<experts {
            XCTAssertEqual(
                candLogits[row].bitPattern, refLogits[row].bitPattern,
                "BF16 gate512 logit ULP mismatch at row \(row)"
            )
        }
    }

    func testPersistentColdPreadPoolAndExactCompressedClonePrefixParity() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let tempDir = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.v3-kvpool-test-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: tempDir) }

        let srcStore = try NanoSparseKVStore(
            device: device,
            directory: tempDir,
            blockIndex: 3,
            rank: 0,
            maximumOwnedRows: 2_048,
            hotCapacity: 64,
            slotID: 0,
            compressionMode: .q8Group64
        )
        let dstStore = try NanoSparseKVStore(
            device: device,
            directory: tempDir,
            blockIndex: 3,
            rank: 0,
            maximumOwnedRows: 2_048,
            hotCapacity: 64,
            slotID: 1,
            compressionMode: .q8Group64
        )

        var rng = NanoSplitMix64(seed: 0x9988_7766_5544_3322)
        var kRow = [UInt16](repeating: 0, count: 256)
        var vRow = [UInt16](repeating: 0, count: 256)
        // Append 320 rows (> 64 hotCapacity -> forces cold SSD spill of rows 0..<256):
        for _ in 0..<320 {
            for d in 0..<256 {
                kRow[d] = Self.f32ToBF16(Float(rng.nextUnit() * 6.0 - 3.0))
                vRow[d] = Self.f32ToBF16(Float(rng.nextUnit() * 6.0 - 3.0))
            }
            try srcStore.appendOwned(keyBF16: kRow, valueBF16: vRow)
        }

        // 1. Test `clonePrefix` bit-exact compressed hot + cold copy (`0` BF16 unpack/repack drift!):
        try dstStore.clonePrefix(from: srcStore, ownedRows: 300, replicatedRows: 0)
        let halfStride = NanoKVCompressionMode.q8Group64.encodedHalfRowBytes
        let allIndices = Array(0..<300)
        var srcEncK = [UInt8](repeating: 0, count: 300 * halfStride)
        var srcEncV = [UInt8](repeating: 0, count: 300 * halfStride)
        var dstEncK = [UInt8](repeating: 0, count: 300 * halfStride)
        var dstEncV = [UInt8](repeating: 0, count: 300 * halfStride)
        try srcEncK.withUnsafeMutableBytes { sk in
            try srcEncV.withUnsafeMutableBytes { sv in
                try srcStore.gatherEncodedRows(
                    localIndices: allIndices,
                    keysRawDestination: sk.baseAddress!,
                    valuesRawDestination: sv.baseAddress!
                )
            }
        }
        try dstEncK.withUnsafeMutableBytes { dk in
            try dstEncV.withUnsafeMutableBytes { dv in
                try dstStore.gatherEncodedRows(
                    localIndices: allIndices,
                    keysRawDestination: dk.baseAddress!,
                    valuesRawDestination: dv.baseAddress!
                )
            }
        }
        XCTAssertEqual(srcEncK, dstEncK, "clonePrefix compressed keys must be byte-for-byte identical")
        XCTAssertEqual(srcEncV, dstEncV, "clonePrefix compressed values must be byte-for-byte identical")

        // 2. Test persistent 4-worker `pread` pool (`TTDD_NANO_PERSISTENT_KV_POOL=1`) vs `concurrentPerform` (`=0`)
        //    across >= 8 non-contiguous cold spans (`spans.count > 2` triggers parallel worker dispatch!):
        let scatteredCold = [2, 3, 11, 19, 20, 35, 48, 63, 77, 92, 108, 129, 144, 175, 199, 221]
        let coldKLen = scatteredCold.count * halfStride

        // Use two fresh stores reading the same flushed cold rows so cold-cache starts clean for both modes:
        let clonePool = try NanoSparseKVStore(
            device: device, directory: tempDir, blockIndex: 3, rank: 0,
            maximumOwnedRows: 2_048, hotCapacity: 64, slotID: 2, compressionMode: .q8Group64
        )
        let cloneGCD = try NanoSparseKVStore(
            device: device, directory: tempDir, blockIndex: 3, rank: 0,
            maximumOwnedRows: 2_048, hotCapacity: 64, slotID: 3, compressionMode: .q8Group64
        )
        try clonePool.clonePrefix(from: srcStore, ownedRows: 300, replicatedRows: 0)
        try cloneGCD.clonePrefix(from: srcStore, ownedRows: 300, replicatedRows: 0)

        var poolK = [UInt8](repeating: 0, count: coldKLen)
        var poolV = [UInt8](repeating: 0, count: coldKLen)
        var gcdK = [UInt8](repeating: 0, count: coldKLen)
        var gcdV = [UInt8](repeating: 0, count: coldKLen)

        try withEnv(["TTDD_NANO_PERSISTENT_KV_POOL": "1"]) {
            try poolK.withUnsafeMutableBytes { pk in
                try poolV.withUnsafeMutableBytes { pv in
                    try clonePool.preadEncodedColdRowsParallel(
                        coldIndices: scatteredCold,
                        keysRawDestination: pk.baseAddress!,
                        valuesRawDestination: pv.baseAddress!
                    )
                }
            }
        }
        try withEnv(["TTDD_NANO_PERSISTENT_KV_POOL": "0"]) {
            try gcdK.withUnsafeMutableBytes { gk in
                try gcdV.withUnsafeMutableBytes { gv in
                    try cloneGCD.preadEncodedColdRowsParallel(
                        coldIndices: scatteredCold,
                        keysRawDestination: gk.baseAddress!,
                        valuesRawDestination: gv.baseAddress!
                    )
                }
            }
        }
        XCTAssertEqual(poolK, gcdK, "Persistent 4-worker pread pool keys must match concurrentPerform byte-for-byte")
        XCTAssertEqual(poolV, gcdV, "Persistent 4-worker pread pool values must match concurrentPerform byte-for-byte")

        // Also test unpacked BF16 `preadColdRowsParallel` parity:
        var poolBF16K = [UInt16](repeating: 0, count: scatteredCold.count * 256)
        var poolBF16V = [UInt16](repeating: 0, count: scatteredCold.count * 256)
        var gcdBF16K = [UInt16](repeating: 0, count: scatteredCold.count * 256)
        var gcdBF16V = [UInt16](repeating: 0, count: scatteredCold.count * 256)
        let altCold = [5, 14, 27, 41, 58, 73, 89, 115, 138, 162, 188, 210]
        try withEnv(["TTDD_NANO_PERSISTENT_KV_POOL": "1"]) {
            try clonePool.preadColdRowsParallel(
                coldIndices: altCold,
                keysDestination: &poolBF16K,
                valuesDestination: &poolBF16V
            )
        }
        try withEnv(["TTDD_NANO_PERSISTENT_KV_POOL": "0"]) {
            try cloneGCD.preadColdRowsParallel(
                coldIndices: altCold,
                keysDestination: &gcdBF16K,
                valuesDestination: &gcdBF16V
            )
        }
        XCTAssertEqual(poolBF16K, gcdBF16K)
        XCTAssertEqual(poolBF16V, gcdBF16V)
    }
}
