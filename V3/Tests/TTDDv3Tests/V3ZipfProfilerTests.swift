import Foundation
import Metal
import MetalBackendV2
import Mistral5Nano
import Package
import TTDDv3
import TTDDv3Packer
import XCTest

final class V2ZipfProfilerTests: XCTestCase {
    private static let expectedMoEBlocks: [Int] = [
        3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37
    ]

    func testBootstrapShaderAndFormatInvariants() throws {
        XCTAssertEqual(V2Constants.mxfp4SliceBytes, 835_584)
        XCTAssertEqual(V2Constants.hobbitSliceBytes, 557_056)
        XCTAssertEqual(V2Constants.mxfp4SliceBytes % V2Constants.pageSize, 0)
        XCTAssertEqual(V2Constants.hobbitSliceBytes % V2Constants.pageSize, 0)
        XCTAssertEqual(Hobbit2D32Layout.paddingOffset + Hobbit2D32Layout.paddingBytes, Hobbit2D32Layout.sliceBytes)
        XCTAssertEqual(
            V2Constants.alignUpU64(1_297_499_142, to: UInt64(V2Constants.tensorAlign)),
            V2Constants.expectedTrunkAlignedBytes
        )
        XCTAssertEqual(
            V2Constants.alignUpU64(V2Constants.expectedTrunkAlignedBytes, to: UInt64(V2Constants.pageSize)),
            V2Constants.expectedTrunkFileBytes
        )
        XCTAssertEqual(
            V2Constants.arenaHeaderBytes
                + V2Constants.pinnedMXFP4Slots * V2Constants.mxfp4SliceBytes
                + (V2Constants.pinnedWarmHobbitSlots + V2Constants.dynamicTier1HobbitSlots + V2Constants.pinnedMTPHobbitSlots)
                * V2Constants.hobbitSliceBytes,
            2_398_748_672
        )

        if let device = MTLCreateSystemDefaultDevice() {
            let lib = try V2ShaderLibrary(device: device)
            XCTAssertNotNil(lib.library.makeFunction(name: "v2_copy_bandwidth_probe"))
        }
    }

    func testManifestBuilderInvariantsAndDeterministicTieBreaking() throws {
        let blockIndices = Self.expectedMoEBlocks
        let ffnLayers = blockIndices.map { $0 + 2 } // synthetic sublayer numbers

        var calHits = [[UInt32]](
            repeating: [UInt32](repeating: 0, count: 512),
            count: 28
        )
        var holdHits = [[UInt32]](
            repeating: [UInt32](repeating: 0, count: 512),
            count: 28
        )

        for ord in 0..<28 {
            for e in 0..<512 {
                // Zipf-like synthetic distribution with intentional ties at rank 52/53 across layers
                let perm = (e * 73 + ord * 19) % 512
                let count: UInt32
                if perm < 96 {
                    count = UInt32(1_000 - perm * 6 + (ord % 5) * 3)
                } else {
                    count = UInt32(max(1, 80 - (perm - 96) / 6))
                }
                calHits[ord][e] = count
                holdHits[ord][e] = count
            }
            // Force exact tie between two experts so lower-ID tie-breaking is tested
            calHits[ord][10] = 5_000
            calHits[ord][400] = 5_000
            holdHits[ord][10] = 500
            holdHits[ord][400] = 500
        }

        let manifest = try V2HotExpertManifest.buildFromHitTables(
            blockIndices: blockIndices,
            ffnLayers: ffnLayers,
            calibrationHits: calHits,
            holdoutHits: holdHits,
            calibrationTokens: 4_608,
            holdoutTokens: 1_152
        )

        let viaPackerFacade = try ZipfProfiler.buildManifestFromHitTables(
            blockIndices: blockIndices,
            ffnLayers: ffnLayers,
            calibrationHits: calHits,
            holdoutHits: holdHits,
            calibrationTokens: 4_608,
            holdoutTokens: 1_152
        )
        XCTAssertEqual(viaPackerFacade, manifest)
        let roundTrip = try JSONDecoder().decode(
            V2HotExpertManifest.self,
            from: JSONEncoder().encode(manifest)
        )
        XCTAssertEqual(roundTrip, manifest)
        XCTAssertEqual(manifest.schemaVersion, 2)
        XCTAssertEqual(manifest.hotCountPerLayer, 96)
        XCTAssertEqual(manifest.mxfp4SlotCount, 1_472)
        XCTAssertEqual(manifest.layers.count, 28)
        XCTAssertEqual(manifest.layers.map(\.blockIndex), Self.expectedMoEBlocks)
        XCTAssertEqual(manifest.layers.reduce(0) { $0 + $1.mxfp4Count }, 1_472)
        XCTAssertGreaterThanOrEqual(manifest.meanHoldoutCoverage, 0.72)

        for layer in manifest.layers {
            XCTAssertEqual(layer.hotExpertIDsByHits.count, 96)
            XCTAssertEqual(layer.hitCounts.count, 96)
            XCTAssertEqual(Set(layer.hotExpertIDsByHits).count, 96)
            XCTAssertTrue(layer.hotExpertIDsByHits.allSatisfy { $0 < 512 })
            XCTAssertTrue(layer.mxfp4Count == 52 || layer.mxfp4Count == 53)
            // Tie-break invariant: ID 10 beats ID 400 at equal 5,000 hits
            XCTAssertEqual(layer.hotExpertIDsByHits[0], 10)
            XCTAssertEqual(layer.hotExpertIDsByHits[1], 400)

            for i in 1..<96 {
                let prevHits = layer.hitCounts[i - 1]
                let curHits = layer.hitCounts[i]
                XCTAssertGreaterThanOrEqual(prevHits, curHits)
                if prevHits == curHits {
                    XCTAssertLessThan(layer.hotExpertIDsByHits[i - 1], layer.hotExpertIDsByHits[i])
                }
            }
        }

        var invalidLayers = manifest.layers
        var duplicateIDs = manifest.layers[0].hotExpertIDsByHits
        duplicateIDs[1] = duplicateIDs[0]
        invalidLayers[0] = V2HotExpertManifest.LayerHotExperts(
            blockIndex: manifest.layers[0].blockIndex,
            ffnLayer: manifest.layers[0].ffnLayer,
            hotExpertIDsByHits: duplicateIDs,
            hitCounts: manifest.layers[0].hitCounts,
            mxfp4Count: manifest.layers[0].mxfp4Count,
            estimatedCoverage: manifest.layers[0].estimatedCoverage
        )
        let invalid = V2HotExpertManifest(
            calibrationTokens: manifest.calibrationTokens,
            holdoutTokens: manifest.holdoutTokens,
            meanHoldoutCoverage: manifest.meanHoldoutCoverage,
            layers: invalidLayers
        )
        XCTAssertThrowsError(try invalid.validate())
    }

    func testRealRouterTraceEntryPointValidatesGeometry() throws {
        let root = URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-fast")
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("cluster.json").path) else {
            throw XCTSkip("model package is not installed; real router trace gate is PENDING")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: root,
            rank: 0,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let blocks = geometry.moeBlockIndices
        var ffnLayers: [Int] = []
        for blockIndex in blocks {
            guard let block = geometry.blocks.first(where: { $0.block == blockIndex }),
                  let ffnLayer = block.ffnLayer
            else {
                XCTFail("missing MoE FFN layer for block \(blockIndex)")
                return
            }
            ffnLayers.append(ffnLayer)
        }
        var calibration = [[UInt32]](repeating: [UInt32](repeating: 0, count: 512), count: 28)
        var holdout = calibration
        for ordinal in 0..<28 {
            for expert in 0..<512 {
                let hits = expert < 96 ? UInt32(1_000 - expert) : 1
                calibration[ordinal][expert] = hits
                holdout[ordinal][expert] = hits
            }
        }
        let trace = ZipfProfiler.V2RouterTrace(
            calibrationTokens: 4_608,
            holdoutTokens: 1_152,
            blockIndices: blocks,
            ffnLayers: ffnLayers,
            calibrationHits: calibration,
            holdoutHits: holdout
        )
        let traceURL = URL(
            fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/.v2-router-trace-\(UUID().uuidString).json"
        )
        try JSONEncoder().encode(trace).write(to: traceURL)
        defer { try? FileManager.default.removeItem(at: traceURL) }

        let result = try ZipfProfiler.runProfile(traceURL: traceURL, modelRoot: root)
        XCTAssertTrue(result.gateQualified)
        XCTAssertEqual(result.manifest.traceQualified, true)
        XCTAssertEqual(result.manifest.layers.map(\.blockIndex), blocks)
        XCTAssertEqual(result.manifest.layers.reduce(0) { $0 + $1.mxfp4Count }, 1_472)
        XCTAssertGreaterThanOrEqual(result.manifest.meanHoldoutCoverage, 0.72)
    }

    func testNodeModelGeometryMatchesMoEBlockOrderIfInstalled() throws {
        let root = URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-fast")
        guard FileManager.default.fileExists(atPath: root.appendingPathComponent("cluster.json").path) else {
            return
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: root,
            rank: 0,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        XCTAssertEqual(geometry.moeBlockIndices, Self.expectedMoEBlocks)
        XCTAssertEqual(geometry.blocks.count, 40)
    }
}
