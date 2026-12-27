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
    case gdnInProjA = "linear_attn.in_proj_a.weight"
    case gdnInProjB = "linear_attn.in_proj_b.weight"
    case hcAttnDown = "attn_hyper_connection.input_mix_weight_down.weight"
    case hcAttnUp = "attn_hyper_connection.input_mix_weight_up.weight"
    case hcMLPDown = "mlp_hyper_connection.input_mix_weight_down.weight"
    case hcMLPUp = "mlp_hyper_connection.input_mix_weight_up.weight"
    case moeRouterGate = "mlp.gate.weight"
    case moeSharedGate = "mlp.shared_expert_gate.weight"
    case moeSharedGateProj = "mlp.shared_expert.gate_proj.weight"
    case moeSharedUp = "mlp.shared_expert.up_proj.weight"
    case moeSharedDown = "mlp.shared_expert.down_proj.weight"

    public func tensorName(layer: Int) -> String {
        "model.language_model.layers.\(layer).\(rawValue)"
    }

    /// Default Core ML output feature name emitted by TTDD's `export_ane_*.py` partition exporters.
    public var defaultOutputFeatureName: String {
        "query_gate"
    }
}

/// Routed-expert gate/up stages are selected per `(layer, expert)` and are not
/// part of the layer-indexed `ANEPrefillStage` set. They still belong to the
/// owner-required ANE placement contract; callers that cannot resolve a
/// verified partition for them must fail closed rather than run Metal.
public enum ANERoutedExpertStage: String, CaseIterable, Codable, Sendable {
    case gate
    case up

    public func tensorName(layer: Int, expert: Int) -> String {
        "routed.layer.\(layer).expert.\(expert)"
    }
}

/// Shared strict all-operation `MLComputePlan` verification used by the
/// router engines as well as the partition loader. Every executable operation
/// must prefer the neural engine; no CPU/GPU fallback is accepted.
enum ANEPlacementVerifier {
    static func validateSynchronously(_ urls: [URL]) throws {
        guard !urls.isEmpty else { return }
        let semaphore = DispatchSemaphore(value: 0)
        final class ResultBox: @unchecked Sendable {
            var error: (any Error)?
        }
        let box = ResultBox()
        Task.detached {
            do {
                for url in urls {
                    try await validate(url)
                }
            } catch {
                box.error = error
            }
            semaphore.signal()
        }
        semaphore.wait()
        if let error = box.error { throw error }
    }

    private static func validate(_ url: URL) async throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        let plan = try await MLComputePlan.load(contentsOf: url, configuration: config)
        guard case .program(let program) = plan.modelStructure,
            let main = program.functions["main"]
        else {
            throw ANEPrefillError.invalidModel("\(url.lastPathComponent) main")
        }
        var executableOperations = 0
        for op in main.block.operations {
            let opName = op.operatorName.split(separator: ".").last ?? ""
            if opName == "const" || opName.hasPrefix("constexpr_") || opName == "cast" {
                continue
            }
            guard let usage = plan.deviceUsage(for: op),
                case .neuralEngine = usage.preferred
            else {
                throw ANEPrefillError.unqualifiedOperation(op.operatorName)
            }
            executableOperations += 1
        }
        guard executableOperations > 0 else {
            throw ANEPrefillError.invalidModel("empty graph \(url.lastPathComponent)")
        }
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

/// Generalized ANE Core ML linear projection partition with strict `MLComputePlan`
/// `.neuralEngine` placement verification (no CPU/GPU fallback allowed).
public final class ANEPrefillPartition: @unchecked Sendable {
    public let descriptor: ANEPrefillPartitionDescriptor
    public let operationNames: [String]
    private let model: MLModel
    private let inputFeatureNames: [String]
    private let outputFeatureName: String

    public init(
        compiledModel: URL,
        descriptor: ANEPrefillPartitionDescriptor,
        inputFeatureName: String = "hidden",
        outputFeatureName: String = "output",
        inputFeatureNames: [String] = []
    ) async throws {
        let featureNames = inputFeatureNames.isEmpty ? [inputFeatureName] : inputFeatureNames
        guard featureNames.count >= 1, descriptor.inputCols % featureNames.count == 0
        else { throw ANEPrefillError.invalidModel("input feature split") }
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
        let splitCols = descriptor.inputCols / featureNames.count
        guard
            featureNames.allSatisfy({ name in
                dims(desc.inputDescriptionsByName[name]) == [descriptor.batchSize, splitCols]
            }), dims(desc.outputDescriptionsByName[outputFeatureName]) == [descriptor.batchSize, descriptor.outputRows]
        else { throw ANEPrefillError.invalidModel("projection dimensions") }

        self.descriptor = descriptor
        self.operationNames = operations
        self.model = loaded
        self.inputFeatureNames = featureNames
        self.outputFeatureName = outputFeatureName
    }

    public func project(_ hidden: [[Float16]]) throws -> [[Float16]] {
        let B = descriptor.batchSize
        let cols = descriptor.inputCols
        let rows = descriptor.outputRows
        guard (1...B).contains(hidden.count),
            hidden.allSatisfy({ $0.count == cols && $0.allSatisfy(\.isFinite) })
        else { throw ANEPrefillError.invalidInput }

        let splitCols = cols / inputFeatureNames.count
        var features: [String: MLFeatureValue] = [:]
        for (part, name) in inputFeatureNames.enumerated() {
            let input = try MLMultiArray(
                shape: [NSNumber(value: B), NSNumber(value: splitCols)], dataType: .float16
            )
            input.withUnsafeMutableBytes { bytes, strides in
                let values = bytes.bindMemory(to: Float16.self)
                for row in 0..<B {
                    for col in 0..<splitCols {
                        let source = row < hidden.count ? hidden[row][part * splitCols + col] : Float16(0)
                        values[row * strides[0] + col * strides[1]] = source
                    }
                }
            }
            features[name] = MLFeatureValue(multiArray: input)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: features)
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

/// Sidecar layout for rank-local compiled ANE prefill artifacts
/// (`models/ane-prefill-<digest>/<rank>/<layer>-<rawValue>.mlmodelc`) plus the
/// Metal-only stages that must never be loaded as ANE partitions.
public struct ANEPrefillLoadConfig: Sendable {
    public enum ConfigError: Error, Equatable {
        case rootPrefix, traversal, rankRange, digestLength
    }

    public static let metalExemptStages: Set<ANEPrefillStage> = [.hcAttnDown, .hcMLPDown, .moeSharedDown]

    public let artifactsRoot: URL
    public let rank: Int
    public let packageDigest: String

    public init(artifactsRoot: URL, rank: Int, packageDigest: String) throws {
        guard !artifactsRoot.path.contains("..") else {
            throw ConfigError.traversal
        }
        guard artifactsRoot.lastPathComponent.hasPrefix("ane-prefill-") else {
            throw ConfigError.rootPrefix
        }
        guard (0..<4).contains(rank) else { throw ConfigError.rankRange }
        guard packageDigest.count == 64 else { throw ConfigError.digestLength }
        self.artifactsRoot = artifactsRoot
        self.rank = rank
        self.packageDigest = packageDigest
    }

    public func compiledModelURL(layer: Int, stage: ANEPrefillStage) -> URL {
        artifactsRoot
            .appending(path: "rank\(rank)", directoryHint: .isDirectory)
            .appending(path: "\(layer)-\(stage.rawValue).mlmodelc", directoryHint: .isDirectory)
    }
}

/// Loads and strictly verifies every compiled artifact under a load config.
/// Unknown stage names in the index are a hard error; missing files are only
/// tolerated when the caller excludes them via `skipStages`.
public enum ANEPrefillArtifactIndex {
    public static func load(
        _ config: ANEPrefillLoadConfig,
        layers: [Int],
        skipStages: Set<ANEPrefillStage> = ANEPrefillLoadConfig.metalExemptStages,
        batchSizeByStage: [ANEPrefillStage: Int] = [:],
        outputFeatureNameByStage: [ANEPrefillStage: String] = [:]
    ) async throws -> ANEPrefillRegistry {
        let registry = ANEPrefillRegistry()
        let indexURL = config.artifactsRoot.appending(path: "rank\(config.rank).json")
        let data = try Data(contentsOf: indexURL)
        struct Entry: Decodable {
            let tensor: String
            let layer: Int
            let stage: String
            let inputCols: Int
            let outputRows: Int
            let batchSize: Int?
            let outputFeatureName: String?
        }
        let entries = try JSONDecoder().decode([Entry].self, from: data)
        let known = Dictionary(uniqueKeysWithValues: ANEPrefillStage.allCases.map { ($0.rawValue, $0) })
        var seenStages = Set<String>()
        for entry in entries {
            guard let stage = known[entry.stage], layers.contains(entry.layer) else {
                throw ANEPrefillError.invalidModel("unmapped artifact stage \(entry.stage) layer \(entry.layer)")
            }
            guard entry.tensor == stage.tensorName(layer: entry.layer) else {
                throw ANEPrefillError.invalidModel(
                    "artifact tensor \(entry.tensor) != \(stage.tensorName(layer: entry.layer))"
                )
            }
            let stageKey = "\(entry.layer):\(stage.rawValue)"
            guard seenStages.insert(stageKey).inserted else {
                throw ANEPrefillError.invalidModel("duplicate artifact stage \(entry.stage) layer \(entry.layer)")
            }
            guard !skipStages.contains(stage) else { continue }
            let batch = entry.batchSize ?? batchSizeByStage[stage] ?? 8
            let descriptor = ANEPrefillPartitionDescriptor(
                layer: entry.layer, stage: stage, rank: config.rank,
                batchSize: batch, inputCols: entry.inputCols, outputRows: entry.outputRows,
                packageDigest: config.packageDigest
            )
            let resolvedOutputName =
                entry.outputFeatureName
                ?? outputFeatureNameByStage[stage]
                ?? stage.defaultOutputFeatureName
            do {
                let partition = try await ANEPrefillPartition(
                    compiledModel: config.compiledModelURL(layer: entry.layer, stage: stage),
                    descriptor: descriptor,
                    outputFeatureName: resolvedOutputName
                )
                registry.register(partition)
            } catch {
                throw ANEPrefillError.invalidModel("\(entry.stage) layer \(entry.layer): \(error)")
            }
        }
        return registry
    }
}

/// Registry of verified ANE prefill partitions keyed by `(layer, stage)`.
public final class ANEPrefillRegistry: @unchecked Sendable {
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
