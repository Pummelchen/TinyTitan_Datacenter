import XCTest
@testable import Runtime

final class ANEPrefillEngineTests: XCTestCase {
    func testStageTensorNamingMatchesPlanV3Layout() {
        XCTAssertEqual(
            ANEPrefillStage.qsaQProj.tensorName(layer: 3),
            "model.language_model.layers.3.self_attn.q_proj.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.gdnInProjQKV.tensorName(layer: 0),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.hcAttnDown.tensorName(layer: 12),
            "model.language_model.layers.12.attn_hyper_connection.input_mix_weight_down.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.moeSharedGate.tensorName(layer: 47),
            "model.language_model.layers.47.mlp.shared_expert_gate.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.qsaIndexQ.tensorName(layer: 3),
            "model.language_model.layers.3.self_attn.indexer.index_q_proj.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.qsaIndexK.tensorName(layer: 3),
            "model.language_model.layers.3.self_attn.indexer.index_k_proj.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.gdnInProjA.tensorName(layer: 0),
            "model.language_model.layers.0.linear_attn.in_proj_a.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.gdnInProjB.tensorName(layer: 0),
            "model.language_model.layers.0.linear_attn.in_proj_b.weight"
        )
        XCTAssertEqual(ANEPrefillStage.allCases.count, 19)
    }

    func testEmptyRegistryReturnsNilAndZeroCount() {
        let registry = ANEPrefillRegistry()
        XCTAssertEqual(registry.count, 0)
        XCTAssertNil(registry.partition(layer: 3, stage: .qsaQProj))
        XCTAssertNil(registry.partition(layer: 0, stage: .gdnInProjQKV))
    }

    func testDescriptorEqualityAndFields() {
        let a = ANEPrefillPartitionDescriptor(
            layer: 3, stage: .qsaQProj, rank: 0, batchSize: 8,
            inputCols: 2560, outputRows: 3072, packageDigest: "abc123"
        )
        let b = ANEPrefillPartitionDescriptor(
            layer: 3, stage: .qsaQProj, rank: 0, batchSize: 8,
            inputCols: 2560, outputRows: 3072, packageDigest: "abc123"
        )
        XCTAssertEqual(a, b)
        XCTAssertEqual(a.stage.tensorName(layer: a.layer), "model.language_model.layers.3.self_attn.q_proj.weight")
    }

    func testLoadConfigValidation() {
        let digest = String(repeating: "a", count: 64)
        XCTAssertThrowsError(
            try ANEPrefillLoadConfig(
                artifactsRoot: URL(fileURLWithPath: "/x/wrong-name", isDirectory: true),
                rank: 0, packageDigest: digest
            )
        ) { XCTAssertEqual($0 as? ANEPrefillLoadConfig.ConfigError, .rootPrefix) }
        XCTAssertThrowsError(
            try ANEPrefillLoadConfig(
                artifactsRoot: URL(fileURLWithPath: "/x/ane-prefill-\(digest)/..", isDirectory: true),
                rank: 0, packageDigest: digest
            )
        ) { XCTAssertEqual($0 as? ANEPrefillLoadConfig.ConfigError, .traversal) }
        XCTAssertThrowsError(
            try ANEPrefillLoadConfig(
                artifactsRoot: URL(fileURLWithPath: "/x/ane-prefill-\(digest)", isDirectory: true),
                rank: 4, packageDigest: digest
            )
        ) { XCTAssertEqual($0 as? ANEPrefillLoadConfig.ConfigError, .rankRange) }
        XCTAssertThrowsError(
            try ANEPrefillLoadConfig(
                artifactsRoot: URL(fileURLWithPath: "/x/ane-prefill-\(digest)", isDirectory: true),
                rank: 1, packageDigest: "short"
            )
        ) { XCTAssertEqual($0 as? ANEPrefillLoadConfig.ConfigError, .digestLength) }
    }

    func testLoadConfigArtifactURLLayoutAndExemptions() throws {
        let digest = String(repeating: "b", count: 64)
        let config = try ANEPrefillLoadConfig(
            artifactsRoot: URL(fileURLWithPath: "/m/ane-prefill-\(digest)", isDirectory: true),
            rank: 2, packageDigest: digest
        )
        let url = config.compiledModelURL(layer: 7, stage: .qsaQProj)
        XCTAssertTrue(url.path.hasSuffix("/ane-prefill-\(digest)/rank2/7-\(ANEPrefillStage.qsaQProj.rawValue).mlmodelc"))
        XCTAssertEqual(ANEPrefillLoadConfig.metalExemptStages, [.hcAttnDown, .hcMLPDown, .moeSharedDown])
    }
}
