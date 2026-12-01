import CoreML
import Foundation

enum ANEPrefillError: Error {
    case invalidModel(String)
    case unqualifiedOperation(String)
    case invalidInput
    case invalidOutput
}

/// Rank-local QSA query and gate projection for up to eight prefill tokens.
final class ANEPrefillQSA {
    static let batchSize = 8
    static let columns = 2560
    static let rows = 3072
    private let model: MLModel
    let operationNames: [String]

    init(compiledModel: URL, rank: Int, layer: Int, packageDigest: String) async throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let plan = try await MLComputePlan.load(contentsOf: compiledModel, configuration: config)
        guard case .program(let program) = plan.modelStructure,
              program.functions.count == 1, let main = program.functions["main"]
        else { throw ANEPrefillError.invalidModel("main") }
        var operations = [String]()
        for op in main.block.operations {
            let name = op.operatorName.split(separator: ".").last
            // Constant materialization has no per-prediction device assignment.
            if name == "const" || name == "constexpr_blockwise_shift_scale" { continue }
            guard op.blocks.isEmpty, let usage = plan.deviceUsage(for: op),
                  case .neuralEngine = usage.preferred
            else { throw ANEPrefillError.unqualifiedOperation(op.operatorName) }
            operations.append(op.operatorName)
        }
        guard !operations.isEmpty else { throw ANEPrefillError.invalidModel("empty graph") }
        operationNames = operations
        let loaded = try MLModel(contentsOf: compiledModel, configuration: config)
        let description = loaded.modelDescription
        guard let metadata = description.metadata[.creatorDefinedKey] as? [String: String],
              metadata["ttdd.tensor"] == "model.language_model.layers.\(layer).self_attn.q_proj.weight",
              metadata["ttdd.rank"] == String(rank), metadata["ttdd.packageDigest"] == packageDigest
        else { throw ANEPrefillError.invalidModel("package binding") }
        func dimensions(_ feature: MLFeatureDescription?) -> [Int]? {
            guard let constraint = feature?.multiArrayConstraint, constraint.dataType == .float16
            else { return nil }
            return constraint.shape.map(\.intValue)
        }
        guard description.inputDescriptionsByName.count == 1, description.outputDescriptionsByName.count == 1,
              dimensions(description.inputDescriptionsByName["hidden"]) == [Self.batchSize, Self.columns],
              dimensions(description.outputDescriptionsByName["query_gate"]) == [Self.batchSize, Self.rows]
        else { throw ANEPrefillError.invalidModel("projection dimensions") }
        model = loaded
    }

    /// Token-major input and result. Padded rows are discarded before state is updated.
    func project(_ hidden: [[Float16]]) throws -> [[Float16]] {
        guard (1...Self.batchSize).contains(hidden.count),
              hidden.allSatisfy({ $0.count == Self.columns && $0.allSatisfy(\.isFinite) })
        else { throw ANEPrefillError.invalidInput }
        let input = try MLMultiArray(shape: [NSNumber(value: Self.batchSize), NSNumber(value: Self.columns)],
                                     dataType: .float16)
        input.withUnsafeMutableBytes { bytes, strides in
            let values = bytes.bindMemory(to: Float16.self)
            for row in 0..<Self.batchSize {
                for col in 0..<Self.columns {
                    values[row * strides[0] + col * strides[1]] = row < hidden.count ? hidden[row][col] : 0
                }
            }
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: ["hidden": MLFeatureValue(multiArray: input)])
        let result = try model.prediction(from: provider)
        guard let output = result.featureValue(for: "query_gate")?.multiArrayValue,
              output.shape.map(\.intValue) == [Self.batchSize, Self.rows], output.dataType == .float16
        else { throw ANEPrefillError.invalidOutput }
        let rows: [[Float16]] = output.withUnsafeBytes { bytes in
            let strides = output.strides.map(\.intValue)
            let values = bytes.bindMemory(to: Float16.self)
            return (0..<hidden.count).map { token in
                (0..<Self.rows).map { row in values[token * strides[0] + row * strides[1]] }
            }
        }
        guard rows.allSatisfy({ $0.allSatisfy(\.isFinite) }) else { throw ANEPrefillError.invalidOutput }
        return rows
    }
}
