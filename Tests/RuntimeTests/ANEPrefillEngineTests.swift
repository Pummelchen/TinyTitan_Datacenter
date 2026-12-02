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
            "model.language_model.layers.47.mlp.shared_expert.gate_proj.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.qsaIndexQ.tensorName(layer: 3),
            "model.language_model.layers.3.self_attn.indexer.index_q_proj.weight"
        )
        XCTAssertEqual(
            ANEPrefillStage.qsaIndexK.tensorName(layer: 3),
            "model.language_model.layers.3.self_attn.indexer.index_k_proj.weight"
        )
        XCTAssertEqual(ANEPrefillStage.allCases.count, 17)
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
}
