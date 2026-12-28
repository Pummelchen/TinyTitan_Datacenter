import CryptoKit
import Foundation
import Mistral5Nano
import Package
import TTDDv2
import TTDDv2Packer
import XCTest

final class V2RouterTraceAndLoaderTests: XCTestCase {
    private static let canonicalMoEBlocks: [Int] = [
        3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37
    ]

    func testRouterTraceRecorderQualificationAnd88MBShortcutSamplesContract() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-v2-trace-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: tempDir) }

        let topo = V2MacroBlockExecutor.canonical40BlockTopology()
        let moeDescriptors = topo.filter { $0.ffn == .moe }
        XCTAssertEqual(moeDescriptors.count, 28)
        let blockIndices = moeDescriptors.map(\.blockIndex)
        let ffnLayers = moeDescriptors.compactMap(\.ffnLayer)
        XCTAssertEqual(blockIndices, Self.canonicalMoEBlocks)
        XCTAssertEqual(ffnLayers.count, 28)

        let recorder = try V2RouterTraceRecorder(
            outputDirectory: tempDir,
            blockIndices: blockIndices,
            ffnLayers: ffnLayers,
            initialSplit: .calibration,
            initialDomain: "swift_cpp",
            autoFlushTokenInterval: 100_000,
            resumeExistingIfPresent: false
        )

        // Build deterministic Zipf top-10 routings and non-zero Float32 shortcut rows
        let batchSize = 1_100
        var routings: [Mistral5NanoRouterResult] = []
        routings.reserveCapacity(batchSize)
        for t in 0..<batchSize {
            let ids = (0..<10).map { k in (k * 3 + (t % 32)) % 512 }
            let wts = [Float](repeating: 0.316, count: 10)
            routings.append(Mistral5NanoRouterResult(expertIDs: ids, weights: wts))
        }
        var shortcutBatch = [Float](repeating: 0, count: 320 * 3_072)
        for i in 0..<shortcutBatch.count {
            shortcutBatch[i] = Float((i % 97) + 1) * 0.0125
        }

        // Record 4 calibration domains (4 * 1,100 = 4,400 calibration tokens >= 4,096)
        let domains = ["swift_cpp", "python_rust", "math_reasoning", "tool_json"]
        for dom in domains {
            recorder.setContext(split: .calibration, domain: dom)
            shortcutBatch.withUnsafeBufferPointer { xBuf in
                for bIdx in blockIndices {
                    // Feed 320 real shortcut rows on the first domain, then hit-only or smaller slices
                    let sampleRows = min(320, batchSize)
                    recorder.recordBatch(
                        blockIndex: bIdx,
                        routings: Array(routings.prefix(sampleRows)),
                        shortcutFloat32Ptr: xBuf.baseAddress,
                        tokenCount: sampleRows
                    )
                    recorder.recordBatch(
                        blockIndex: bIdx,
                        routings: Array(routings.dropFirst(sampleRows)),
                        shortcutFloat32Ptr: nil,
                        tokenCount: batchSize - sampleRows
                    )
                }
            }
        }

        // Before holdout tokens are recorded, `traceQualified` must still be false!
        XCTAssertFalse(recorder.currentSnapshot().traceQualified)

        // Switch to holdout via `v2_trace_control.json` and record 1,100 holdout tokens (>= 1,024)
        let ctrl = V2RouterTraceRecorder.ControlFilePayload(
            split: "holdout",
            domain: "holdout_eval",
            flushSequence: 1
        )
        try JSONEncoder().encode(ctrl).write(to: recorder.controlFileURL, options: .atomic)
        recorder.pollControlIfNeeded(force: true)

        for bIdx in blockIndices {
            recorder.recordBatch(
                blockIndex: bIdx,
                routings: routings,
                shortcutFloat32Ptr: nil,
                tokenCount: batchSize
            )
        }
        try recorder.flush()

        // Verify `v1_router_trace.json` decodes directly into `ZipfProfiler.V2RouterTrace`!
        let jsonData = try Data(contentsOf: recorder.traceJSONURL)
        let decodedForPacker = try JSONDecoder().decode(ZipfProfiler.V2RouterTrace.self, from: jsonData)
        XCTAssertEqual(decodedForPacker.schemaVersion, 2)
        XCTAssertEqual(decodedForPacker.calibrationTokens, 4_400)
        XCTAssertEqual(decodedForPacker.holdoutTokens, 1_100)
        XCTAssertEqual(decodedForPacker.blockIndices, blockIndices)
        XCTAssertEqual(decodedForPacker.ffnLayers, ffnLayers)

        let fullPayload = try JSONDecoder().decode(V2RouterTraceRecorder.TraceJSONPayload.self, from: jsonData)
        XCTAssertTrue(fullPayload.traceQualified)
        XCTAssertEqual(fullPayload.calibrationDomainTokens.count, 4)
        XCTAssertEqual(fullPayload.shortcutSampleCount, 256)
        XCTAssertEqual(fullPayload.shortcutSampleBytes, 88_473_600)

        // Verify `shortcut_samples_f32.bin` is exact `28 * 256 * 3072 * 4 = 88,473,600` bytes
        let attrs = try FileManager.default.attributesOfItem(atPath: recorder.shortcutSamplesURL.path)
        let fileSize = (attrs[.size] as? NSNumber)?.intValue ?? 0
        XCTAssertEqual(fileSize, V2RouterTraceRecorder.expectedShortcutSampleFileBytes)
        XCTAssertEqual(fileSize, 88_473_600)

        // Verify hot-expert manifest builds cleanly from the recorded hit tables
        let hotManifest = try V2HotExpertManifest.buildFromHitTables(
            blockIndices: decodedForPacker.blockIndices,
            ffnLayers: decodedForPacker.ffnLayers,
            calibrationHits: decodedForPacker.calibrationHits,
            holdoutHits: decodedForPacker.holdoutHits,
            calibrationTokens: decodedForPacker.calibrationTokens,
            holdoutTokens: decodedForPacker.holdoutTokens,
            traceQualified: fullPayload.traceQualified
        )
        XCTAssertEqual(hotManifest.traceQualified, true)
        XCTAssertEqual(hotManifest.mxfp4SlotCount, 1_472)
    }

    func testArtifactLoaderFailClosedDigestSizeAndTrunkSchemaValidation() throws {
        let rootDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-v2-loader-test-\(UUID().uuidString)", isDirectory: true)
        let node1Dir = rootDir.appendingPathComponent("node1", isDirectory: true)
        try FileManager.default.createDirectory(at: node1Dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: rootDir) }

        // Missing manifest must fail closed with `.missingFile`
        XCTAssertThrowsError(
            try V2ArtifactLoader.validateNodeArtifacts(v2RootDirectory: rootDir, rank: 0)
        ) { err in
            guard case V2ArtifactLoader.LoaderError.missingFile(_) = err else {
                return XCTFail("expected missingFile, got \(err)")
            }
        }

        // Write compact synthetic files (testing `enforceProductionFileSizes: false` + full SHA-256 verification)
        var fileEntries: [V2NodeManifest.FileEntry] = []
        for fileName in V2ArtifactLoader.expectedFileSizes.keys.sorted() {
            let payload = Data("synthetic-\(fileName)-rank0".utf8)
            let url = node1Dir.appendingPathComponent(fileName)
            try payload.write(to: url)
            let sha = SHA256.hash(data: payload).map { String(format: "%02x", $0) }.joined()
            fileEntries.append(
                V2NodeManifest.FileEntry(
                    name: fileName,
                    byteCount: UInt64(payload.count),
                    sha256: sha
                )
            )
        }

        // Build 2,688 valid hotExpertSlots (1,472 MXFP4 + 1,216 HOBBIT)
        let topo = V2MacroBlockExecutor.canonical40BlockTopology()
        let moeBlocks = topo.filter { $0.ffn == .moe }
        var hotSlots: [V2NodeManifest.HotExpertSlotEntry] = []
        hotSlots.reserveCapacity(V2Constants.pinnedHotTargetSlots)
        var mxOff = UInt64(V2MemoryArena.pinnedMXFP4Offset)
        var hbOff = UInt64(V2MemoryArena.pinnedWarmHobbitOffset)
        var hotCursor: UInt64 = 0
        for (ord, blk) in moeBlocks.enumerated() {
            let mxCount = (ord < 16) ? 53 : 52 // 16*53 + 12*52 = 848 + 624 = 1,472
            for e in 0..<96 {
                let isMX = e < mxCount
                let sz = isMX ? V2Constants.mxfp4SliceBytes : V2Constants.hobbitSliceBytes
                let arenaOff = isMX ? mxOff : hbOff
                if isMX { mxOff += UInt64(sz) } else { hbOff += UInt64(sz) }
                hotSlots.append(
                    V2NodeManifest.HotExpertSlotEntry(
                        moeOrdinal: ord,
                        blockIndex: blk.blockIndex,
                        expertID: UInt16(e),
                        isMXFP4: isMX,
                        fileOffset: hotCursor,
                        arenaOffset: arenaOff,
                        byteCount: sz
                    )
                )
                hotCursor += UInt64(sz)
            }
        }

        let validManifest = V2NodeManifest(
            schemaVersion: 1,
            rank: 0,
            nodeName: "node1",
            sourceManifestDigest: "deadbeef",
            trunkRawBytes: 1_024,
            trunkAlignedBytes: 1_024,
            files: fileEntries,
            trunkTensors: [],
            hotExpertSlots: hotSlots
        )
        let manifestURL = node1Dir.appendingPathComponent("manifest_v2.json")
        try JSONEncoder().encode(validManifest).write(to: manifestURL)

        // 1. Valid SHA-256 + relaxed size passes `validateNodeArtifacts(..., enforceProductionFileSizes: false)`
        let checked = try V2ArtifactLoader.validateNodeArtifacts(
            v2RootDirectory: rootDir,
            rank: 0,
            verifyDigests: true,
            enforceProductionFileSizes: false
        )
        XCTAssertEqual(checked.nodeName, "node1")

        // 2. Enforcing production Rev-9 file sizes rejects compact synthetic files fail-closed
        XCTAssertThrowsError(
            try V2ArtifactLoader.validateNodeArtifacts(
                v2RootDirectory: rootDir,
                rank: 0,
                verifyDigests: false,
                enforceProductionFileSizes: true
            )
        )

        // 3. Corrupting 1 byte of `codebooks4d_v2.bin` triggers `.digestMismatch` fail-closed!
        try Data("tampered-codebooks-payload!!".utf8).write(
            to: node1Dir.appendingPathComponent("codebooks4d_v2.bin")
        )
        // Match byte length so size check passes and SHA-256 check catches the corruption:
        let origLen = Int(fileEntries.first(where: { $0.name == "codebooks4d_v2.bin" })!.byteCount)
        let wrongBytesSameLen = Data([UInt8](repeating: 0xAA, count: origLen))
        try wrongBytesSameLen.write(to: node1Dir.appendingPathComponent("codebooks4d_v2.bin"))

        XCTAssertThrowsError(
            try V2ArtifactLoader.validateNodeArtifacts(
                v2RootDirectory: rootDir,
                rank: 0,
                verifyDigests: true,
                enforceProductionFileSizes: false
            )
        ) { err in
            guard case V2ArtifactLoader.LoaderError.digestMismatch(let file, _, _) = err else {
                return XCTFail("expected digestMismatch, got \(err)")
            }
            XCTAssertEqual(file, "codebooks4d_v2.bin")
        }
    }
}
