import CoreML
import Foundation

public enum ANEPrefillStage: String, CaseIterable, Codable, Sendable {
    case qsaQProj = "self_attn.q_proj.weight"
    case qsaKProj = "self_attn.k_proj.weight"
    case qsaVProj = "self_attn.v_proj.weight"
    case qsaOProj = "self_attn.o_proj.weight"
    case qsaIndexQ = "self_attn.indexer.index_q_proj.weight"
    case qsaIndexK = "self_attn.indexer.index_k_proj.weight"
    case gdnInProjQKV = "linear_attn.in_proj_qkv.weight"
    case gdnInProjZ = "linear_attn.in_proj_z.weight"
    case gdnOutProj = "linear_attn.out_proj.weight"
    case hcAttnDown = "attn_hyper_connection.input_mix_weight_down.weight"
    case hcAttnUp = "attn_hyper_connection.input_mix_weight_up.weight"
    case hcMLPDown = "mlp_hyper_connection.input_mix_weight_down.weight"
    case hcMLPUp = "mlp_hyper_connection.input_mix_weight_up.weight"
    case moeRouterGate = "mlp.gate.weight"
    case moeSharedGate = "mlp.shared_expert.gate_proj.weight"
    case moeSharedUp = "mlp.shared_expert.up_proj.weight"
    case moeSharedDown = "mlp.shared_expert.down_proj.weight"

    public func tensorName(layer: Int) -> String {
        "model.language_model.layers.\(layer).\(rawValue)"
    }
}

public struct ANEPrefillPartitionDescriptor: Equatable, Sendable {
    public let layer: Int
    public let stage: ANEPrefillStage
    public let rank: Int
    public let batchSize: Int
    public let inputCols: Int
    public let outputRows: Int
    public let packageDigest: String

    public init(
        layer: Int,
        stage: ANEPrefillStage,
        rank: Int,
        batchSize: Int,
        inputCols: Int,
        outputRows: Int,
        packageDigest: String
    ) {
        self.layer = layer
        self.stage = stage
        self.rank = rank
        self.batchSize = batchSize
        self.inputCols = inputCols
        self.outputRows = outputRows
        self.packageDigest = packageDigest
    }
}

/// Generalized ANE-only Core ML linear projection partition with strict `MLComputePlan`
/// `.neuralEngine` placement verification (no CPU/GPU fallback allowed).
public final class ANEPrefillPartition {
    public let descriptor: ANEPrefillPartitionDescriptor
    public let operationNames: [String]
    private let model: MLModel
    private let inputFeatureName: String
    private let outputFeatureName: String

    public init(
        compiledModel: URL,
        descriptor: ANEPrefillPartitionDescriptor,
        inputFeatureName: String = "hidden",
        outputFeatureName: String = "output"
    ) async throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let plan = try await MLComputePlan.load(contentsOf: compiledModel, configuration: config)
        guard case .program(let program) = plan.modelStructure,
              program.functions.count == 1, let main = program.functions["main"]
        else { throw ANEPrefillError.invalidModel("main") }

        var operations: [String] = []
        for op in main.block.operations {
            let name = op.operatorName.split(separator: ".").last
            if name == "const" || name == "constexpr_blockwise_shift_scale" { continue }
            guard op.blocks.isEmpty,
                  let usage = plan.deviceUsage(for: op),
                  case .neuralEngine = usage.preferred
            else { throw ANEPrefillError.unqualifiedOperation(op.operatorName) }
            operations.append(op.operatorName)
        }
        guard !operations.isEmpty else { throw ANEPrefillError.invalidModel("empty graph") }

        let loaded = try MLModel(contentsOf: compiledModel, configuration: config)
        let desc = loaded.modelDescription
        guard let metadata = desc.metadata[.creatorDefinedKey] as? [String: String],
              metadata["ttdd.tensor"] == descriptor.stage.tensorName(layer: descriptor.layer),
              metadata["ttdd.rank"] == String(descriptor.rank),
              metadata["ttdd.packageDigest"] == descriptor.packageDigest
        else { throw ANEPrefillError.invalidModel("package binding") }

        func dims(_ feature: MLFeatureDescription?) -> [Int]? {
            guard let c = feature?.multiArrayConstraint, c.dataType == .float16 else { return nil }
            return c.shape.map(\.intValue)
        }
        guard dims(desc.inputDescriptionsByName[inputFeatureName]) == [descriptor.batchSize, descriptor.inputCols],
              dims(desc.outputDescriptionsByName[outputFeatureName]) == [descriptor.batchSize, descriptor.outputRows]
        else { throw ANEPrefillError.invalidModel("projection dimensions") }

        self.descriptor = descriptor
        self.operationNames = operations
        self.model = loaded
        self.inputFeatureName = inputFeatureName
        self.outputFeatureName = outputFeatureName
    }

    public func project(_ hidden: [[Float16]]) throws -> [[Float16]] {
        let B = descriptor.batchSize
        let cols = descriptor.inputCols
        let rows = descriptor.outputRows
        guard (1...B).contains(hidden.count),
              hidden.allSatisfy({ $0.count == cols && $0.allSatisfy(\.isFinite) })
        else { throw ANEPrefillError.invalidInput }

        let input = try MLMultiArray(shape: [NSNumber(value: B), NSNumber(value: cols)], dataType: .float16)
        input.withUnsafeMutableBytes { bytes, strides in
            let values = bytes.bindMemory(to: Float16.self)
            for row in 0..<B {
                for col in 0..<cols {
                    values[row * strides[0] + col * strides[1]] = row < hidden.count ? hidden[row][col] : 0
                }
            }
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [inputFeatureName: MLFeatureValue(multiArray: input)])
        let result = try model.prediction(from: provider)
        guard let output = result.featureValue(for: outputFeatureName)?.multiArrayValue,
              output.shape.map(\.intValue) == [B, rows],
              output.dataType == .float16
        else { throw ANEPrefillError.invalidOutput }

        let outRows: [[Float16]] = output.withUnsafeBytes { bytes in
            let strides = output.strides.map(\.intValue)
            let values = bytes.bindMemory(to: Float16.self)
            return (0..<hidden.count).map { token in
                (0..<rows).map { r in values[token * strides[0] + r * strides[1]] }
            }
        }
        guard outRows.allSatisfy({ $0.allSatisfy(\.isFinite) }) else {
            throw ANEPrefillError.invalidOutput
        }
        return outRows
    }
}

/// Registry of verified ANE prefill partitions keyed by `(layer, stage)`.
public final class ANEPrefillRegistry {
    private var partitions: [String: ANEPrefillPartition] = [:]

    public init() {}

    public func register(_ partition: ANEPrefillPartition) {
        let key = Self.key(layer: partition.descriptor.layer, stage: partition.descriptor.stage)
        partitions[key] = partition
    }

    public func partition(layer: Int, stage: ANEPrefillStage) -> ANEPrefillPartition? {
        partitions[Self.key(layer: layer, stage: stage)]
    }

    public var count: Int { partitions.count }

    private static func key(layer: Int, stage: ANEPrefillStage) -> String {
        "\(layer):\(stage.rawValue)"
    }
}
