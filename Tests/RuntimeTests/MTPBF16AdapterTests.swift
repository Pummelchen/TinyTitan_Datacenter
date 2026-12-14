import Core
import Foundation
import Package
@testable import Packer
@testable import Runtime
import XCTest

final class MTPBF16AdapterTests: XCTestCase {
    func testProductionInventoryContainsAll31OriginalShapes() throws {
        let inventory = MTPBF16TensorInventory.production

        XCTAssertEqual(inventory.count, 31)
        XCTAssertEqual(inventory, MTPIntegrationConfiguration.production.expectedMTPShapes.mapValues { $0.map(Int.init) })
        XCTAssertEqual(inventory["mtp.layers.0.mlp.experts.gate_up_proj"], [512, 1280, 2560])
        XCTAssertEqual(inventory["mtp.layers.0.mlp.experts.down_proj"], [512, 2560, 640])
        XCTAssertEqual(inventory["mtp.layers.0.self_attn.q_proj.weight"], [12288, 2560])
        XCTAssertEqual(inventory["mtp.pre_fc_norm_hidden.weight"], [10240])
        XCTAssertEqual(Set(inventory.keys).filter { !$0.hasPrefix("mtp.") }, [])
    }

    func testVerifiedSourcePreservesEveryNameShapeAndByteIncluding3DExperts() throws {
        let shapes = MTPAdapterFixture.smallShapes
        let fixture = try MTPAdapterFixture.source(shapes: shapes)
        defer { fixture.cleanup() }

        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: shapes)

        XCTAssertEqual(Set(adapter.descriptors.keys), Set(shapes.keys))
        for (name, shape) in shapes {
            let descriptor = try adapter.descriptor(named: name)
            XCTAssertEqual(descriptor.shape, shape)
            XCTAssertEqual(descriptor.byteLength, UInt64(shape.reduce(1, *) * 2))
            XCTAssertEqual(try adapter.tensor(named: name).bytes, fixture.payload(name: name))
        }
        let gateUp = "mtp.layers.0.mlp.experts.gate_up_proj"
        XCTAssertEqual(try adapter.readExpert(named: gateUp, expert: 1), fixture.payload(name: gateUp).suffix(24))
        XCTAssertEqual(
            try adapter.readExpert(named: gateUp, expert: 1, offset: 4, length: 8),
            fixture.payload(name: gateUp).subdata(in: 28..<36)
        )
        XCTAssertThrowsError(try adapter.readExpert(named: gateUp, expert: 2))
        XCTAssertThrowsError(try adapter.readExpert(named: gateUp, expert: 0, offset: 22, length: 4))
    }

    func testVerifiedPackageUsesWholeBF16PlacementsAndExcludesPadding() throws {
        let shapes = MTPAdapterFixture.smallShapes
        let fixture = try MTPAdapterFixture.package(shapes: shapes)
        defer { fixture.cleanup() }

        let adapter = try MTPBF16TensorAdapter(packageRoot: fixture.root, expectedShapes: shapes)

        XCTAssertEqual(adapter.descriptors.count, 31)
        for (name, shape) in shapes {
            XCTAssertEqual(try adapter.descriptor(named: name).shape, shape)
            XCTAssertEqual(try adapter.tensor(named: name).bytes, fixture.payload(name: name))
        }
        let down = "mtp.layers.0.mlp.experts.down_proj"
        XCTAssertEqual(try adapter.readExpert(named: down, expert: 1), fixture.payload(name: down).suffix(24))
    }

    func testReadsAreBoundedAndRangeChecked() throws {
        var shapes = MTPAdapterFixture.smallShapes
        shapes["mtp.fc_hidden.weight"] = [2, 3]
        let fixture = try MTPAdapterFixture.source(shapes: shapes)
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(
            sourceRoot: fixture.root, expectedShapes: shapes, maximumReadBytes: 8
        )

        XCTAssertEqual(try adapter.read(named: "mtp.fc_hidden.weight", offset: 4, length: 8).count, 8)
        XCTAssertThrowsError(try adapter.tensor(named: "mtp.fc_hidden.weight"))
        XCTAssertThrowsError(try adapter.read(named: "mtp.fc_hidden.weight", offset: 0, length: 12))
        XCTAssertThrowsError(try adapter.read(named: "mtp.fc_hidden.weight", offset: 6, length: 8))
        XCTAssertThrowsError(try adapter.read(named: "mtp.absent", offset: 0, length: 2))
    }

    func testMissingNonBF16AndDigestCorruptSourcesAreRejected() throws {
        var missing = MTPAdapterFixture.smallShapes
        missing.removeValue(forKey: "mtp.fc_hidden.weight")
        let missingFixture = try MTPAdapterFixture.source(shapes: missing)
        defer { missingFixture.cleanup() }
        XCTAssertThrowsError(
            try MTPBF16TensorAdapter(
                sourceRoot: missingFixture.root, expectedShapes: MTPAdapterFixture.smallShapes
            ))

        let nonBF16Fixture = try MTPAdapterFixture.source(
            shapes: MTPAdapterFixture.smallShapes, nonBF16Name: "mtp.fc_hidden.weight"
        )
        defer { nonBF16Fixture.cleanup() }
        XCTAssertThrowsError(
            try MTPBF16TensorAdapter(
                sourceRoot: nonBF16Fixture.root, expectedShapes: MTPAdapterFixture.smallShapes
            ))

        let corruptFixture = try MTPAdapterFixture.source(shapes: MTPAdapterFixture.smallShapes)
        defer { corruptFixture.cleanup() }
        let payload = corruptFixture.root.appendingPathComponent("model_weights.bin")
        var bytes = try Data(contentsOf: payload)
        bytes[bytes.count - 1] ^= 0xFF
        try bytes.write(to: payload)
        XCTAssertThrowsError(
            try MTPBF16TensorAdapter(
                sourceRoot: corruptFixture.root, expectedShapes: MTPAdapterFixture.smallShapes
            ))
    }

    func testMissingAndDigestCorruptPackagesAreRejected() throws {
        var missing = MTPAdapterFixture.smallShapes
        missing.removeValue(forKey: "mtp.fc_hidden.weight")
        let missingFixture = try MTPAdapterFixture.package(shapes: missing)
        defer { missingFixture.cleanup() }
        XCTAssertThrowsError(
            try MTPBF16TensorAdapter(
                packageRoot: missingFixture.root, expectedShapes: MTPAdapterFixture.smallShapes
            ))

        let corruptFixture = try MTPAdapterFixture.package(shapes: MTPAdapterFixture.smallShapes)
        defer { corruptFixture.cleanup() }
        let payload = corruptFixture.root.appendingPathComponent("payloads/dense.bin")
        var bytes = try Data(contentsOf: payload)
        bytes[0] ^= 0xFF
        try bytes.write(to: payload)
        XCTAssertThrowsError(
            try MTPBF16TensorAdapter(
                packageRoot: corruptFixture.root, expectedShapes: MTPAdapterFixture.smallShapes
            ))
    }

    func testPrimitiveAdapterRunsPreFCWithRealBF16MatrixReads() throws {
        let shapes = MTPAdapterFixture.preFCShapes
        let fixture = try MTPAdapterFixture.source(shapes: shapes, identityMatrices: true)
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: shapes)
        XCTAssertEqual(
            try adapter.read(named: "mtp.fc_hidden.weight", offset: 0, length: 5_120),
            fixture.payload(name: "mtp.fc_hidden.weight").prefix(5_120))
        XCTAssertEqual(try adapter.gemv(named: "mtp.fc_embedding.weight", input: [1] + [Float](repeating: 0, count: 2_559)).first, 1)
        let primitives = MTPDraftPrimitiveAdapter(tensors: adapter)
        var hidden = [Float](repeating: 0, count: 10_240)
        var embedding = [Float](repeating: 0, count: 2_560)
        hidden[0] = 1
        embedding[0] = 2

        let result = try primitives.preFC(hidden: hidden, embedding: embedding)

        let embeddingScale = 1 / sqrt(Float(4) / 2_560 + 1e-6)
        let expectedEmbedding = independentAdapterFP16(4 * embeddingScale)
        let collapsed = independentAdapterFP16(result.normalizedHidden[0] / 4)
        let fused = independentAdapterFP16(collapsed + expectedEmbedding)
        for stream in 0..<4 {
            XCTAssertEqual(result.residual[stream * 2_560], fused)
        }
        XCTAssertEqual(result.residual.count, 10_240)
    }

    func testPrimitiveAdapterConnectsAllThreeHyperConnectionReads() throws {
        let shapes = MTPAdapterFixture.hyperConnectionShapes
        let fixture = try MTPAdapterFixture.source(shapes: shapes)
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: shapes)
        let primitives = MTPDraftPrimitiveAdapter(tensors: adapter)
        var residual = [Float](repeating: 0, count: 10_240)
        for stream in 0..<4 { residual[stream * 2_560] = Float(stream + 1) }

        let expected = expectedAdapterHCRead(fixture: fixture, residual: residual)
        for part in [MTPHyperConnectionPart.mixer, .attention, .mlp] {
            let result = try primitives.hyperConnectionRead(part, residual: residual)
            XCTAssertEqual(result.input[0], expected)
            XCTAssertEqual(result.input.count, 2_560)
            XCTAssertEqual(result.normalized.count, 10_240)
        }
    }

    func testPrimitiveAdapterWritesBothLayerHyperConnectionsWithRealBF16Injection() throws {
        let shapes = [
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": [4, 10_240],
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": [4, 10_240]
        ]
        let fixture = try MTPAdapterFixture.source(shapes: shapes)
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: shapes)
        let primitives = MTPDraftPrimitiveAdapter(tensors: adapter)
        var residual = [Float](repeating: 1, count: 10_240)
        var block = [Float](repeating: 0, count: 2_560)
        residual[2_560] = 2
        block[0] = 0.5

        for part in [MTPHyperConnectionPart.attention, .mlp] {
            let result = try primitives.hyperConnectionWrite(
                part, residual: residual,
                normalized: [Float](repeating: 1, count: 10_240), blockOutput: block
            )
            XCTAssertEqual(result.count, 10_240)
            for stream in 0..<4 {
                XCTAssertEqual(result[stream * 2_560], stream == 1 ? 2.5 : 1.5)
            }
        }
    }

    func testPrimitiveAdapterQSAUsesFusedIndexProjectionAndDraftKVState() throws {
        let shapes = [
            "mtp.layers.0.self_attn.q_proj.weight": [16, 2],
            "mtp.layers.0.self_attn.k_proj.weight": [8, 2],
            "mtp.layers.0.self_attn.v_proj.weight": [8, 2],
            "mtp.layers.0.self_attn.o_proj.weight": [2, 8],
            "mtp.layers.0.self_attn.q_norm.weight": [8],
            "mtp.layers.0.self_attn.k_norm.weight": [8],
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": [8, 2],
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight": [4],
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight": [4]
        ]
        let overrides = [
            "mtp.layers.0.self_attn.q_proj.weight": Data(count: 16 * 2 * 2),
            "mtp.layers.0.self_attn.k_proj.weight": Data(count: 8 * 2 * 2),
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": Data(count: 8 * 2 * 2),
            "mtp.layers.0.self_attn.v_proj.weight": adapterMatrix(
                rows: 8, columns: 2,
                entries: [
                    (0, 0, 1), (1, 1, 1), (2, 0, 0.5)
                ]),
            "mtp.layers.0.self_attn.o_proj.weight": adapterMatrix(
                rows: 2, columns: 8,
                entries: [
                    (0, 0, 1), (1, 1, 1)
                ])
        ]
        let fixture = try MTPAdapterFixture.source(shapes: shapes, overrides: overrides)
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: shapes)
        let primitives = MTPDraftPrimitiveAdapter(tensors: adapter)
        let state = MTPDraftQSAState()

        let output = try primitives.qsa(input: [1, 1], position: 0, state: state)

        XCTAssertEqual(output, [0.5, 0.5])
        XCTAssertEqual(state.keys.count, 8)
        XCTAssertEqual(state.values, [1, 1, 0.5, 0, 0, 0, 0, 0])
        XCTAssertEqual(state.indexerKeys.count, 4)
        XCTAssertThrowsError(try primitives.qsa(input: [1], position: 0, state: state))
        XCTAssertEqual(state.keys.count, 8)
    }

    func testPrimitiveAdapterMoEReadsRoutedExpertAndSharedBF16Tensors() throws {
        let shapes = [
            "mtp.layers.0.mlp.gate.weight": [2, 2],
            "mtp.layers.0.mlp.experts.gate_up_proj": [2, 4, 2],
            "mtp.layers.0.mlp.experts.down_proj": [2, 2, 2],
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight": [2, 2],
            "mtp.layers.0.mlp.shared_expert.up_proj.weight": [2, 2],
            "mtp.layers.0.mlp.shared_expert.down_proj.weight": [2, 2],
            "mtp.layers.0.mlp.shared_expert_gate.weight": [1, 2]
        ]
        let gateUp = adapterMatrix(
            rows: 8, columns: 2,
            entries: [
                (0, 0, 1), (2, 0, 2)
            ])
        let down = adapterMatrix(rows: 4, columns: 2, entries: [(0, 0, 1)])
        let router = adapterMatrix(rows: 2, columns: 2, entries: [(1, 0, -100)])
        let fixture = try MTPAdapterFixture.source(
            shapes: shapes,
            overrides: [
                "mtp.layers.0.mlp.experts.gate_up_proj": gateUp,
                "mtp.layers.0.mlp.experts.down_proj": down,
                "mtp.layers.0.mlp.gate.weight": router,
                "mtp.layers.0.mlp.shared_expert.gate_proj.weight": Data(count: 2 * 2 * 2),
                "mtp.layers.0.mlp.shared_expert.up_proj.weight": Data(count: 2 * 2 * 2),
                "mtp.layers.0.mlp.shared_expert.down_proj.weight": Data(count: 2 * 2 * 2),
                "mtp.layers.0.mlp.shared_expert_gate.weight": Data(count: 1 * 2 * 2)
            ]
        )
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: shapes)
        let primitives = MTPDraftPrimitiveAdapter(tensors: adapter)

        XCTAssertEqual(
            try primitives.moe(input: [1, 0]),
            [independentAdapterFP16(2 / (1 + exp(-1))), 0]
        )
        XCTAssertThrowsError(try primitives.moe(input: [1, .nan]))
    }
    func testCPUExpertBatchRetainsFP32WhenRequested() throws {
        let name = "mtp.layers.0.mlp.experts.gate_up_proj"
        let fixture = try MTPAdapterFixture.source(
            shapes: [name: [1, 1, 2]],
            overrides: [name: adapterMatrix(rows: 1, columns: 2, entries: [(0, 0, 1)])]
        )
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: [name: [1, 1, 2]])

        let result = try adapter.expertGEMVBatch(
            named: name, experts: [0], inputs: [[1.0005, 0]], precision: .fp32
        )

        XCTAssertEqual(result[0][0].bitPattern, Float(1.0005).bitPattern)
        XCTAssertNotEqual(result[0][0], Float(Float16(result[0][0])))
    }

    func testRouterProjectionRetainsFP32ResultWhenRequested() throws {
        let name = "mtp.layers.0.mlp.gate.weight"
        let fixture = try MTPAdapterFixture.source(
            shapes: [name: [2, 2]],
            overrides: [name: adapterMatrix(rows: 2, columns: 2, entries: [(0, 0, 1)])]
        )
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: [name: [2, 2]])

        let result = try adapter.gemv(
            named: name, input: [1.0005, 0], precision: .fp32
        )

        XCTAssertEqual(result[0].bitPattern, Float(1.0005).bitPattern)
        XCTAssertNotEqual(result[0], Float(Float16(result[0])))
    }

    func testZeroCentredNormWeightUsesTTPlusOneFold() throws {
        let name = "mtp.pre_fc_norm_hidden.weight"
        let fixture = try MTPAdapterFixture.source(
            shapes: [name: [1]], overrides: [name: Data([0x00, 0xBF])]
        )
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: [name: [1]])

        let value = try adapter.bf16Values(named: name)[0]

        XCTAssertEqual(value, 0.5)
        XCTAssertEqual(value.bitPattern, Float(0.5).bitPattern)
    }

    func testBF16NormWeightPreservedWhenFP16WouldOverflow() throws {
        let name = "mtp.pre_fc_norm_hidden.weight"
        let fixture = try MTPAdapterFixture.source(
            shapes: [name: [1]], overrides: [name: Data([0x80, 0x47])]
        )
        defer { fixture.cleanup() }
        let adapter = try MTPBF16TensorAdapter(sourceRoot: fixture.root, expectedShapes: [name: [1]])

        let value = try adapter.bf16Values(named: name)[0]

        XCTAssertEqual(value, 65_536)
        XCTAssertEqual(value.bitPattern, Float(65_536).bitPattern)
        XCTAssertEqual(Float16(value), .infinity)
    }
}

private func expectedAdapterHCRead(fixture: MTPAdapterFixture, residual: [Float]) -> Float {
    let prefix = "mtp.hyper_connection_mixer"
    let norms = adapterDecodedBF16(fixture.payload(name: "\(prefix).hc_norm.weight")).map {
        independentAdapterBF16($0 + 1)
    }
    let down = adapterDecodedBF16(fixture.payload(name: "\(prefix).input_mix_weight_down.weight"))
    let up = adapterDecodedBF16(fixture.payload(name: "\(prefix).input_mix_weight_up.weight"))
    var normalized = [Float](repeating: 0, count: 10_240)
    for stream in 0..<4 {
        let base = stream * 2_560
        let slice = Array(residual[base..<(base + 2_560)])
        let scale = 1 / sqrt(slice.reduce(Float.zero) { $0 + $1 * $1 } / 2_560 + 1e-6)
        for column in 0..<2_560 {
            normalized[base + column] = independentAdapterFP16(
                slice[column] * scale * norms[base + column]
            )
        }
    }
    let low = (0..<320).map { row in
        independentAdapterFP16(
            (0..<10_240).reduce(Float.zero) { $0 + down[row * 10_240 + $1] * normalized[$1] }
        )
    }
    let activated = low.map { value in
        let scaled = value / 4
        return independentAdapterFP16(scaled / (1 + exp(-scaled)))
    }
    let mixed = (0..<10_240).map { row in
        independentAdapterFP16(
            (0..<320).reduce(Float.zero) { $0 + up[row * 320 + $1] * activated[$1] }
        )
    }
    let column = 0
    return independentAdapterFP16(
        (0..<4).reduce(Float.zero) { sum, stream in
            let index = stream * 2_560 + column
            let gate = independentAdapterFP16(1 / (1 + exp(-mixed[index])))
            return sum + gate * normalized[index]
        } / 4)
}

private func adapterDecodedBF16(_ data: Data) -> [Float] {
    (0..<(data.count / 2)).map { index in
        let bits = UInt16(data[index * 2]) | UInt16(data[index * 2 + 1]) << 8
        return Float(bitPattern: UInt32(bits) << 16)
    }
}

private func independentAdapterFP16(_ value: Float) -> Float {
    Float(Float16(value))
}

private func independentAdapterBF16(_ value: Float) -> Float {
    let bits = value.bitPattern
    return Float(bitPattern: (bits &+ 0x7FFF &+ ((bits >> 16) & 1)) & 0xFFFF_0000)
}

private func adapterMatrix(
    rows: Int, columns: Int, entries: [(row: Int, column: Int, value: Float)]
) -> Data {
    var data = Data(count: rows * columns * 2)
    for entry in entries {
        let bits = UInt16(independentAdapterBF16(entry.value).bitPattern >> 16)
        let offset = (entry.row * columns + entry.column) * 2
        data[offset] = UInt8(truncatingIfNeeded: bits)
        data[offset + 1] = UInt8(truncatingIfNeeded: bits >> 8)
    }
    return data
}

private struct MTPAdapterFixture {
    let root: URL
    let shapes: [String: [Int]]
    let payloads: [String: Data]

    static let smallShapes: [String: [Int]] = {
        var result: [String: [Int]] = [:]
        for name in MTPBF16TensorInventory.production.keys { result[name] = [2, 2] }
        result["mtp.layers.0.mlp.experts.gate_up_proj"] = [2, 3, 4]
        result["mtp.layers.0.mlp.experts.down_proj"] = [2, 4, 3]
        return result
    }()

    static let preFCShapes: [String: [Int]] = [
        "mtp.fc_embedding.weight": [2560, 2560],
        "mtp.fc_hidden.weight": [2560, 2560],
        "mtp.pre_fc_norm_embedding.weight": [2560],
        "mtp.pre_fc_norm_hidden.weight": [10240]
    ]

    static let hyperConnectionShapes: [String: [Int]] = [
        "mtp.hyper_connection_mixer.hc_norm.weight": [10240],
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight": [320, 10240],
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight": [10240, 320],
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight": [10240],
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": [320, 10240],
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": [10240, 320],
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": [10240],
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": [320, 10240],
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": [10240, 320]
    ]

    func payload(name: String) -> Data { payloads[name] ?? Data() }
    func cleanup() { try? FileManager.default.removeItem(at: root) }

    static func source(
        shapes: [String: [Int]], nonBF16Name: String? = nil, identityMatrices: Bool = false,
        overrides: [String: Data] = [:]
    ) throws -> MTPAdapterFixture {
        let root = temporaryRoot("source")
        let fm = FileManager.default
        try fm.createDirectory(at: root.appendingPathComponent("packed_experts"), withIntermediateDirectories: true)
        try fm.createDirectory(at: root.appendingPathComponent("tokenizer"), withIntermediateDirectories: true)
        var payloads: [String: Data] = [:]
        for (index, name) in shapes.keys.sorted().enumerated() {
            let shape = shapes[name] ?? []
            payloads[name] = payload(
                shape: shape, seed: UInt8(index + 1),
                identity: identityMatrices && (name == "mtp.fc_hidden.weight" || name == "mtp.fc_embedding.weight"),
                norm: name.hasSuffix("norm.weight") || name.contains("norm_hidden") || name.contains("norm_embedding")
            )
            if name.contains("input_mix_weight") || name.contains("block_inject_weight") {
                payloads[name] = Data(count: shape.reduce(1, *) * 2)
            }
            if let override = overrides[name] {
                precondition(override.count == shape.reduce(1, *) * 2)
                payloads[name] = override
            }
        }
        let model = try residentFile(shapes: shapes, payloads: payloads, nonBF16Name: nonBF16Name)
        try model.write(to: root.appendingPathComponent("model_weights.bin"))
        let layer = Data(count: 16_384)
        try layer.write(to: root.appendingPathComponent("packed_experts/layer_00.bin"))
        let tensors = [
            "gate": ["offset": 0, "size": 2048, "dtype": "U32", "shape": [64, 64], "bits": 4],
            "gate_scales": ["offset": 2048, "size": 128, "dtype": "BF16", "shape": [64, 1]],
            "gate_biases": ["offset": 2176, "size": 128, "dtype": "BF16", "shape": [64, 1]]
        ]
        let layout: [String: Any] = [
            "expertStride": 16_384, "numLayers": 1, "expertsPerLayer": 1,
            "layers": [
                [
                    "layer": 0, "file": "layer_00.bin", "expertsPerLayer": 1,
                    "experts": [["expert": 0, "offset": 0, "size": 2304, "tensors": tensors]]
                ]
            ]
        ]
        let layoutData = try JSONSerialization.data(withJSONObject: layout, options: [.sortedKeys])
        try layoutData.write(to: root.appendingPathComponent("packed_experts/layout.json"))
        let ple: [String: Any] = [
            "layer_multipliers": [1, 2, 3], "ngram_heads_offsets": (0..<16).map { $0 },
            "ngram_heads_vocab_sizes": Array(repeating: 1, count: 16), "eos_token_id": 0,
            "ngram_size": 3, "heads_per_ngram": 8, "ple_n_heads": 16, "ple_head_dim": 2,
            "table_file": "ngram_table.bin", "table_dtype": "float16"
        ]
        let pleData = try JSONSerialization.data(withJSONObject: ple, options: [.sortedKeys])
        try pleData.write(to: root.appendingPathComponent("ple_constants.json"))
        let ngram = Data(count: 64)
        try ngram.write(to: root.appendingPathComponent("ngram_table.bin"))
        var fileData = [
            "model_weights.bin": model, "packed_experts/layer_00.bin": layer,
            "packed_experts/layout.json": layoutData, "ple_constants.json": pleData,
            "ngram_table.bin": ngram
        ]
        for path in [
            "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/config.json", "tokenizer/chat_template.jinja"
        ] {
            let data = Data("{}".utf8)
            try data.write(to: root.appendingPathComponent(path))
            fileData[path] = data
        }
        var files: [String: [String: Any]] = [:]
        for (path, data) in fileData {
            files[path] = ["size": data.count, "sha256": Core.Digest.sha256(data).hex]
        }
        let arch: [String: Any] = [
            "family": "qwen38flash", "hiddenSize": 64, "ffnIntermediate": 64,
            "moeIntermediateSize": 64, "numLayers": 1, "numExperts": 1, "vocabSize": 16,
            "numHeads": 24, "numKVHeads": 2, "fullHeadDim": 256,
            "linearNumKHeads": 16, "linearNumVHeads": 48,
            "linearKeyHeadDim": 128, "linearValueHeadDim": 128
        ]
        let manifest: [String: Any] = [
            "magic": "SSDAI", "versionMajor": 1, "versionMinor": 1,
            "modelID": "adapter-fixture", "sourceSnapshotHash": "adapter-source", "arch": arch,
            "quant": [
                "routedExpert": [
                    "weightBits": 4, "scheme": "affine", "scaleType": "BF16", "biasType": "BF16", "groupSize": 64
                ]
            ],
            "files": files, "expertsPerLayer": 1, "numLayers": 1, "expertStride": 16_384
        ]
        let manifestData = try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys])
        try manifestData.write(to: root.appendingPathComponent("manifest.json"))
        files["manifest.json"] = ["size": manifestData.count, "sha256": Core.Digest.sha256(manifestData).hex]
        let receipt: [String: Any] = [
            "schemaVersion": 1, "toolVersion": "fixture", "verificationTimestamp": "2026-11-30T00:00:00Z",
            "sourceRevision": "adapter-source", "modelDirectoryPath": root.path,
            "manifestSha256": Core.Digest.sha256(manifestData).hex, "files": files
        ]
        try JSONSerialization.data(withJSONObject: receipt, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("verified-install.json"))
        return MTPAdapterFixture(root: root, shapes: shapes, payloads: payloads)
    }

    static func package(shapes: [String: [Int]]) throws -> MTPAdapterFixture {
        let root = temporaryRoot("package")
        try FileManager.default.createDirectory(at: root.appendingPathComponent("payloads"), withIntermediateDirectories: true)
        var dense = Data()
        var placements: [TensorPlacement] = []
        var payloads: [String: Data] = [:]
        let rank = try XCTUnwrap(Rank(rawValue: 0))
        for (index, name) in shapes.keys.sorted().enumerated() {
            let shape = shapes[name] ?? []
            let data = payload(shape: shape, seed: UInt8(index + 1), identity: false, norm: false)
            payloads[name] = data
            let offset = UInt64(dense.count)
            dense.append(data)
            dense.append(Data(count: Int(align(UInt64(dense.count), to: 16_384) - UInt64(dense.count))))
            placements.append(
                try TensorPlacement(
                    tensor: TensorID(rawValue: name), shape: TensorShape(dimensions: shape.map(UInt64.init)),
                    logicalRange: nil, payloadPath: PackagePath(rawValue: "payloads/dense.bin"),
                    payloadRange: ByteRange(offset: offset, length: UInt64(dense.count) - offset),
                    authoritativeOwner: rank, physicalReplicas: [], consumers: [rank]
                ))
        }
        try dense.write(to: root.appendingPathComponent("payloads/dense.bin"))
        let path = try PackagePath(rawValue: "payloads/dense.bin")
        let receipt = PackageReceipt(
            sourceDigest: Core.Digest.sha256(Data("source".utf8)),
            fileDigests: [
                path: Core.Digest.sha256(dense)
            ])
        let nodes = try (1...4).map { try NodeID(name: "node\($0)") }
        let node = nodes[0]
        let placeholders = Dictionary(
            uniqueKeysWithValues: nodes.map {
                ($0, Core.Digest.sha256(Data([UInt8($0.rank.rawValue)])))
            })
        let provisionalIdentity = try ClusterIdentity(
            protocolVersion: 2, packageFormatVersion: NodePackageManifest.currentFormatVersion,
            modelIdentity: "adapter-fixture", topologyIdentity: "test",
            nodePackageDigests: placeholders
        )
        let provisional = try NodePackageManifest(
            node: node, rank: rank, clusterIdentity: provisionalIdentity,
            verificationState: .verified, placements: placements
        )
        let packageDigest = try V3PackageIdentity.digest(manifest: provisional, receipt: receipt)
        var packageDigests = placeholders
        packageDigests[node] = packageDigest
        let identity = try ClusterIdentity(
            protocolVersion: 2, packageFormatVersion: NodePackageManifest.currentFormatVersion,
            modelIdentity: "adapter-fixture", topologyIdentity: "test", nodePackageDigests: packageDigests
        )
        let manifest = try NodePackageManifest(
            node: node, rank: rank, clusterIdentity: identity,
            verificationState: .verified, placements: placements
        )
        try manifest.canonicalEncoding().write(to: root.appendingPathComponent("manifest.json"))
        try CanonicalJSON.encode(receipt).write(to: root.appendingPathComponent("receipt.json"))
        return MTPAdapterFixture(root: root, shapes: shapes, payloads: payloads)
    }

    private static func residentFile(
        shapes: [String: [Int]], payloads: [String: Data], nonBF16Name: String?
    ) throws -> Data {
        let names = shapes.keys.sorted()
        let nameBase = 24 + names.count * 72
        var nameData = Data()
        var nameOffsets: [Int] = []
        for name in names {
            nameOffsets.append(nameBase + nameData.count)
            nameData.append(Data(name.utf8))
        }
        let indexSize = align(UInt64(nameBase + nameData.count), to: 16_384)
        var cursor = indexSize
        var offsets: [UInt64] = []
        for name in names {
            cursor = align(cursor, to: 16)
            offsets.append(cursor)
            cursor += UInt64(payloads[name]?.count ?? 0)
        }
        var data = Data()
        appendLE(indexSize, to: &data)
        appendLE(cursor - indexSize, to: &data)
        appendLE(UInt64(names.count), to: &data)
        for (index, name) in names.enumerated() {
            appendLE(UInt32(nameOffsets[index]), to: &data)
            appendLE(UInt16(name.utf8.count), to: &data)
            data.append(name == nonBF16Name ? 2 : 1)
            data.append(0)
            appendLE(offsets[index], to: &data)
            appendLE(UInt64(payloads[name]?.count ?? 0), to: &data)
            var wire = (shapes[name] ?? []).map(UInt32.init)
            wire.append(contentsOf: repeatElement(0, count: 4 - wire.count))
            for dimension in wire { appendLE(dimension, to: &data) }
            for _ in 0..<4 { appendLE(UInt64(0), to: &data) }
        }
        data.append(nameData)
        data.append(Data(count: Int(indexSize) - data.count))
        for (index, name) in names.enumerated() {
            data.append(payloads[name] ?? Data())
            if index + 1 < names.count {
                data.append(Data(count: Int(align(UInt64(data.count), to: 16) - UInt64(data.count))))
            }
        }
        return data
    }

    private static func payload(shape: [Int], seed: UInt8, identity: Bool, norm: Bool) -> Data {
        if norm { return Data(repeatingBF16: 0x3F80, count: shape.reduce(1, *)) }
        if identity, shape.count == 2, shape[0] == shape[1] {
            var result = Data(count: shape.reduce(1, *) * 2)
            for index in 0..<shape[0] {
                let offset = (index * shape[1] + index) * 2
                result[offset] = 0x80
                result[offset + 1] = 0x3F
            }
            return result
        }
        var result = Data()
        for index in 0..<shape.reduce(1, *) {
            let value = UInt16(truncatingIfNeeded: index &* 31 &+ Int(seed))
            appendLE(value, to: &result)
        }
        return result
    }

    private static func temporaryRoot(_ label: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("ttdd-mtp-adapter-\(label)-\(UUID().uuidString)")
    }

    private static func align(_ value: UInt64, to alignment: UInt64) -> UInt64 {
        (value + alignment - 1) / alignment * alignment
    }
}

private extension Data {
    init(repeatingBF16 value: UInt16, count: Int) {
        self.init()
        for _ in 0..<count {
            append(UInt8(truncatingIfNeeded: value))
            append(UInt8(truncatingIfNeeded: value >> 8))
        }
    }
}

private func appendLE<T: FixedWidthInteger>(_ value: T, to data: inout Data) {
    var little = value.littleEndian
    withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
}
