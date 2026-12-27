import Foundation
import XCTest
@testable import Package

final class Mistral5NanoPackageReaderTests: XCTestCase {
    private var temporaryRoots: [URL] = []

    override func tearDown() {
        for root in temporaryRoots {
            try? FileManager.default.removeItem(at: root)
        }
        temporaryRoots.removeAll()
        super.tearDown()
    }

    func testValidatesSyntheticFastPackageAndReadsTensorAndExpert() throws {
        let fixture = try makeFixture()
        let reader = try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0)

        XCTAssertEqual(reader.cluster.format, Mistral5NanoLayout.format)
        XCTAssertEqual(reader.cluster.profile, "fast")
        XCTAssertEqual(reader.node.node, "node1")
        XCTAssertEqual(reader.node.rank, 0)
        XCTAssertEqual(reader.cluster.architecture.blocks.count, 40)
        XCTAssertEqual(reader.node.expertBlocks.count, 28)
        XCTAssertEqual(reader.node.mtpExpertBlocks.count, 1)
        XCTAssertEqual(reader.tensorShards["layers.0.example.weight"]?.shape ?? [], [16])

        let tensor = try reader.readTensorBytes(named: "layers.0.example.weight")
        XCTAssertEqual(tensor, Data(fixture.trunkData.prefix(32)))

        let record = try reader.readExpertRecord(kind: .routed, block: fixture.firstMoEBlock, expert: 0)
        XCTAssertEqual(record.count, Int(Mistral5NanoLayout.expertRecordBytes))
        XCTAssertEqual(record.first, fixture.expertMarker)
    }

    func testRejectsInvalidExpertRecordGeometry() throws {
        let fixture = try makeFixture()
        let clusterURL = fixture.root.appendingPathComponent("cluster.json")
        try mutateJSON(at: clusterURL) { object in
            var layout = object["expert_layout"] as! [String: Any]
            layout["record_bytes"] = 835_583
            object["expert_layout"] = layout
        }

        XCTAssertThrowsError(try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0)) {
            error in
            guard case Mistral5NanoPackageError.invalidGeometry = error else {
                return XCTFail("expected invalidGeometry, got \(error)")
            }
        }
    }

    func testRejectsDeclaredFileSizeMismatch() throws {
        let fixture = try makeFixture()
        let manifestURL = fixture.root.appendingPathComponent("node1/manifest.json")
        try mutateJSON(at: manifestURL) { object in
            var files = object["files"] as! [[String: Any]]
            files[0]["size"] = 63
            object["files"] = files
        }

        XCTAssertThrowsError(try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0)) {
            error in
            guard case Mistral5NanoPackageError.invalidFile = error else {
                return XCTFail("expected invalidFile, got \(error)")
            }
        }
    }

    func testRejectsTensorRangeOutsideFile() throws {
        let fixture = try makeFixture()
        let manifestURL = fixture.root.appendingPathComponent("node1/manifest.json")
        try mutateJSON(at: manifestURL) { object in
            var shards = object["tensor_shards"] as! [[String: Any]]
            shards[0]["offset"] = 48
            object["tensor_shards"] = shards
        }

        XCTAssertThrowsError(try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0)) {
            error in
            guard case Mistral5NanoPackageError.invalidRange = error else {
                return XCTFail("expected invalidRange, got \(error)")
            }
        }
    }

    func testTypedGeometryMapsFortyBlocksAndExpertLayout() throws {
        let fixture = try makeFixture()
        let reader = try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)

        XCTAssertEqual(geometry.blocks.count, 40)
        XCTAssertEqual(geometry.blocks.map(\.block), Array(0..<40))
        XCTAssertEqual(geometry.sparseBlockIndices, [3, 7, 12, 17, 22, 27, 32, 36])
        XCTAssertEqual(geometry.gdpBlockIndices.count, 32)
        XCTAssertEqual(geometry.moeBlockIndices.count, 28)
        XCTAssertEqual(geometry.denseBlockIndices, [0, 1, 38, 39])
        XCTAssertEqual(geometry.noFFNBlockIndices, [2, 6, 11, 16, 21, 26, 31, 35])
        XCTAssertEqual(geometry.sublayerToBlock.count, 72)
        XCTAssertEqual(geometry.sublayerToBlock[5], 3)
        XCTAssertEqual(geometry.routedExpertBlocksByBlock[3]?.recordBytes, 835_584)
        XCTAssertEqual(geometry.mtpExpertBlocks.count, 1)
    }

    func testActualSourceParamsValidateAgainstClusterAndReadAsMetadata() throws {
        let fixture = try makeFixture()
        let reader = try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0)
        let paramsData = try mistral5NanoParamsFixtureData()
        let params = try Mistral5NanoModelParams(data: paramsData)
        try params.validate(cluster: reader.cluster)

        let metadata = fixture.root.appendingPathComponent("metadata", isDirectory: true)
        try FileManager.default.createDirectory(
            at: metadata, withIntermediateDirectories: true)
        try paramsData.write(to: metadata.appendingPathComponent("params.json"))
        XCTAssertEqual(
            try reader.readMetadataFile(named: "params.json"), paramsData)
        XCTAssertEqual(
            try Mistral5NanoModelParams(reader: reader), params)
    }

    func testTensorCatalogCoversAllActualNodeTensorNames() throws {
        let fixture = try makeFixture()
        let reader = try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let manifest = try decoder.decode(
            Mistral5NanoNodeManifest.self,
            from: mistral5NanoNode1ManifestFixtureData())
        let shards = Dictionary(
            uniqueKeysWithValues: manifest.tensorShards.map { ($0.name, $0) })
        try Mistral5NanoTensorCatalog.validate(
            geometry: geometry, tensorShards: shards)

        let block0 = geometry.blocks[0]
        XCTAssertEqual(block0.mixerLayer, 0)
        XCTAssertEqual(block0.ffnLayer, 1)
        let block3 = geometry.blocks[3]
        XCTAssertEqual(block3.mixerLayer, 5)
        XCTAssertEqual(block3.ffnLayer, 5)
        let block39 = geometry.blocks[39]
        XCTAssertEqual(block39.mixerLayer, 70)
        XCTAssertEqual(block39.ffnLayer, 71)

        var missing = shards
        missing.removeValue(forKey: "layers.0.attention.wq.weight")
        XCTAssertThrowsError(
            try Mistral5NanoTensorCatalog.validate(
                geometry: geometry, tensorShards: missing))
    }

    func testRejectsNegativeRecordCountAndPinnedDigestMismatch() throws {
        let fixture = try makeFixture()
        let reader = try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0)
        // Matching external manifest pin succeeds:
        _ = try Mistral5NanoPackageReader(
            rootDirectory: fixture.root,
            rank: 0,
            expectedManifestDigest: reader.manifestDigest
        )
        // Mismatched external manifest pin fails closed:
        XCTAssertThrowsError(
            try Mistral5NanoPackageReader(
                rootDirectory: fixture.root,
                rank: 0,
                expectedManifestDigest: String(repeating: "0", count: 64)
            ))

        // Negative record_count fails closed without trapping:
        let manifestURL = fixture.root.appendingPathComponent("node1/manifest.json")
        try mutateJSON(at: manifestURL) { object in
            var blocks = (object["expert_blocks"] as? [[String: Any]]) ?? []
            if !blocks.isEmpty {
                blocks[0]["record_count"] = -1
            }
            object["expert_blocks"] = blocks
        }
        XCTAssertThrowsError(try Mistral5NanoPackageReader(rootDirectory: fixture.root, rank: 0))
    }

    private struct Fixture {
        let root: URL
        let trunkData: Data
        let expertMarker: UInt8
        let firstMoEBlock: Int
    }

    private func makeFixture() throws -> Fixture {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-mistral5nano-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        temporaryRoots.append(root)
        let node = root.appendingPathComponent("node1", isDirectory: true)
        try FileManager.default.createDirectory(at: node, withIntermediateDirectories: true)

        let trunkData = Data((0..<64).map { UInt8($0) })
        try trunkData.write(to: node.appendingPathComponent("trunk.bin"))
        let expertMarker: UInt8 = 0xAB
        let expertsSize: Int = 28 * 512 * 835_584
        let mtpSize: Int = 512 * 835_584
        try writeSparseFile(
            at: node.appendingPathComponent("experts.bin"), size: UInt64(expertsSize),
            firstByte: expertMarker)
        try writeSparseFile(
            at: node.appendingPathComponent("mtp_experts.bin"), size: UInt64(mtpSize),
            firstByte: nil)

        let sparseBlocks = Set([3, 7, 12, 17, 22, 27, 32, 36])
        let denseBlocks = Set([0, 1, 38, 39])
        let noneBlocks = Set([2, 6, 11, 16, 21, 26, 31, 35])
        let moeBlocks = Set((0..<40).filter { !noneBlocks.contains($0) && !denseBlocks.contains($0) })

        var sublayerIndex = 0
        var blocks: [[String: Any]] = []
        for block in 0..<40 {
            let sublayerCount = noneBlocks.contains(block) ? 1 : 2
            let sublayers = Array(sublayerIndex..<(sublayerIndex + sublayerCount))
            sublayerIndex += sublayerCount
            blocks.append([
                "block": block,
                "mixer": sparseBlocks.contains(block) ? "sparse" : "gdp",
                "ffn": moeBlocks.contains(block) ? "moe"
                    : (denseBlocks.contains(block) ? "dense" : "none"),
                "sublayers": sublayers,
            ])
        }
        let moeBlockNumbers = moeBlocks.sorted()
        let routedBlocks = moeBlockNumbers.enumerated().map { index, block -> [String: Any] in
            [
                "block": block,
                "file": "experts.bin",
                "index": index,
                "kind": "routed",
                "offset": index * 512 * 835_584,
                "raw_sublayer": block * 2,
                "record_bytes": 835_584,
                "record_count": 512,
            ]
        }
        let mtpBlocks: [[String: Any]] = [[
            "block": 0,
            "file": "mtp_experts.bin",
            "index": 0,
            "kind": "mtp",
            "offset": 0,
            "raw_sublayer": 0,
            "record_bytes": 835_584,
            "record_count": 512,
        ]]
        let files: [[String: Any]] = [
            ["path": "experts.bin", "size": expertsSize],
            ["path": "mtp_experts.bin", "size": mtpSize],
            ["path": "trunk.bin", "size": trunkData.count],
        ]

        let tensorShards: [[String: Any]] = [
            [
                "block": 0,
                "component": "attention",
                "file": "trunk.bin",
                "layout": "row_major",
                "length": 32,
                "name": "layers.0.example.weight",
                "node": "node1",
                "offset": 0,
                "output_dtype": "BF16",
                "rank": 0,
                "replicated": false,
                "shape": [16],
                "source_dtype": "BF16",
                "source_name": "layers.0.example.weight",
                "source_range": [0, 16],
                "source_shape": [16],
                "split_dim": 0,
            ],
            [
                "block": 0,
                "component": "control",
                "file": "trunk.bin",
                "layout": "row_major",
                "length": 16,
                "name": "layers.0.router_biases",
                "node": "node1",
                "offset": 32,
                "output_dtype": "F32",
                "rank": 0,
                "replicated": false,
                "shape": [4],
                "source_dtype": "F32",
                "source_name": "layers.0.router_biases",
                "source_range": [0, 4],
                "source_shape": [4],
                "split_dim": 0,
            ],
        ]
        let nodeManifest: [String: Any] = [
            "format": Mistral5NanoLayout.nodeFormat,
            "version": 1,
            "node": "node1",
            "rank": 0,
            "model": Mistral5NanoLayout.modelName,
            "profile": "fast",
            "tensor_shards": tensorShards,
            "expert_blocks": routedBlocks,
            "mtp_expert_blocks": mtpBlocks,
            "files": files,
        ]
        try writeJSON(nodeManifest, to: node.appendingPathComponent("manifest.json"))

        let cluster: [String: Any] = [
            "format": Mistral5NanoLayout.format,
            "version": 1,
            "model": Mistral5NanoLayout.modelName,
            "profile": "fast",
            "nodes": Mistral5NanoLayout.nodeNames,
            "ranks": 4,
            "node_manifests": [
                "node1": "node1/manifest.json",
                "node2": "node2/manifest.json",
                "node3": "node3/manifest.json",
                "node4": "node4/manifest.json",
            ],
            "expert_layout": [
                "block_size": 32,
                "channels_per_rank": 1024,
                "experts_per_block": 512,
                "intermediate_size": 4096,
                "layout": "w1(1024 rows, 24 blocks) then w2(768 rows, 32 blocks)",
                "mtp_blocks": mtpBlocks,
                "record_bytes": 835_584,
                "routed_blocks": routedBlocks,
                "w1_bytes": 417_792,
                "w2_bytes": 417_792,
            ],
            "architecture": [
                "block_count": 40,
                "blocks": blocks,
            ],
            "skipped": ["mtp": false, "vision": false],
        ]
        try writeJSON(cluster, to: root.appendingPathComponent("cluster.json"))
        return Fixture(
            root: root, trunkData: trunkData, expertMarker: expertMarker,
            firstMoEBlock: moeBlockNumbers[0])
    }

    private func writeSparseFile(at url: URL, size: UInt64, firstByte: UInt8?) throws {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: size)
        if let firstByte {
            try handle.seek(toOffset: 0)
            try handle.write(contentsOf: Data([firstByte]))
        }
        try handle.close()
    }

    private func writeJSON(_ object: Any, to url: URL) throws {
        let data = try JSONSerialization.data(
            withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url)
    }

    private func mutateJSON(
        at url: URL, _ body: (inout [String: Any]) throws -> Void
    ) throws {
        let data = try Data(contentsOf: url)
        var object = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        try body(&object)
        try writeJSON(object, to: url)
    }
}
