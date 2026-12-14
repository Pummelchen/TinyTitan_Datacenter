import Core
import CoreML
import Foundation
import Package

/// Node-only strict placement, determinism and numerical qualification for the
/// rank-local GDN in_proj_a/in_proj_b Q8 projections.
@main
enum ANEGDNAuxQualification {
    enum Failure: Error {
        case usage
        case packageIdentity
        case sourceExtent
        case invalidModel(String)
        case unqualifiedOperation(String, String)
        case nonDeterministic
        case parity(Int)
    }

    struct Report: Encodable {
        let rank: Int
        let layer: Int
        let stage: String
        let packageDigest: String
        let neuralEngineOperations: [String]
        let comparedElements: Int
        let mismatches: Int
        let maxAbsoluteError: Float
        let repeatedDeterministic: Bool
        let paddedPartialDeterministic: Bool
        let toleranceAbsolute: Float
        let toleranceRelative: Float
    }

    final class Projection: @unchecked Sendable {
        let operationNames: [String]
        private let model: MLModel

        init(compiledModel: URL, tensor: String, rank: Int, packageDigest: String) async throws {
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndNeuralEngine
            let plan = try await MLComputePlan.load(contentsOf: compiledModel, configuration: config)
            guard case .program(let program) = plan.modelStructure,
                program.functions.count == 1, let main = program.functions["main"]
            else { throw Failure.invalidModel("main") }
            var operations: [String] = []
            for op in main.block.operations {
                let name = op.operatorName.split(separator: ".").last
                if name == "const" || name == "constexpr_blockwise_shift_scale" { continue }
                guard op.blocks.isEmpty, let usage = plan.deviceUsage(for: op)
                else { throw Failure.unqualifiedOperation(op.operatorName, "unknown") }
                guard case .neuralEngine = usage.preferred
                else {
                    throw Failure.unqualifiedOperation(
                        op.operatorName, String(describing: usage.preferred))
                }
                operations.append(op.operatorName)
            }
            guard !operations.isEmpty else { throw Failure.invalidModel("empty graph") }
            let loaded = try MLModel(contentsOf: compiledModel, configuration: config)
            let desc = loaded.modelDescription
            guard let metadata = desc.metadata[.creatorDefinedKey] as? [String: String],
                metadata["ttdd.tensor"] == tensor,
                metadata["ttdd.rank"] == String(rank),
                metadata["ttdd.packageDigest"] == packageDigest
            else { throw Failure.invalidModel("package binding") }
            func dims(_ feature: MLFeatureDescription?) -> [Int]? {
                guard let constraint = feature?.multiArrayConstraint,
                    constraint.dataType == .float16
                else { return nil }
                return constraint.shape.map(\.intValue)
            }
            guard dims(desc.inputDescriptionsByName["hidden"]) == [8, 5_120],
                dims(desc.outputDescriptionsByName["query_gate"]) == [8, 12]
            else { throw Failure.invalidModel("projection dimensions") }
            operationNames = operations
            model = loaded
        }

        func project(_ hidden: [[Float16]]) throws -> [[Float16]] {
            guard (1...8).contains(hidden.count),
                hidden.allSatisfy({ $0.count == 5_120 && $0.allSatisfy(\.isFinite) })
            else { throw Failure.invalidModel("input") }
            let input = try MLMultiArray(shape: [8, 5_120], dataType: .float16)
            input.withUnsafeMutableBytes { bytes, strides in
                let values = bytes.bindMemory(to: Float16.self)
                for row in 0..<8 {
                    for column in 0..<5_120 {
                        values[row * strides[0] + column * strides[1]] =
                            row < hidden.count ? hidden[row][column] : Float16(0)
                    }
                }
            }
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "hidden": MLFeatureValue(multiArray: input)
            ])
            let result = try model.prediction(from: provider)
            guard let output = result.featureValue(for: "query_gate")?.multiArrayValue,
                output.shape.map(\.intValue) == [8, 12], output.dataType == .float16
            else { throw Failure.invalidModel("output") }
            let rows: [[Float16]] = output.withUnsafeBytes { bytes in
                let strides = output.strides.map(\.intValue)
                let values = bytes.bindMemory(to: Float16.self)
                return (0..<hidden.count).map { token in
                    (0..<12).map { row in values[token * strides[0] + row * strides[1]] }
                }
            }
            guard rows.allSatisfy({ $0.allSatisfy(\.isFinite) })
            else { throw Failure.invalidModel("nonfinite output") }
            return rows
        }
    }

    static func main() async {
        do { try await qualify() } catch {
            FileHandle.standardError.write(Data("ANE GDN auxiliary qualification failed: \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func qualify() async throws {
        let args = CommandLine.arguments
        guard args.count == 5, let layer = Int(args[3]),
            (0..<48).contains(layer), layer % 4 == 0,
            args[4] == "gdnInProjA" || args[4] == "gdnInProjB"
        else { throw Failure.usage }
        let stage = args[4]
        let suffix = stage == "gdnInProjA" ? "linear_attn.in_proj_a.weight" : "linear_attn.in_proj_b.weight"
        let tensor = "model.language_model.layers.\(layer).\(suffix)"
        let root = URL(fileURLWithPath: args[2], isDirectory: true)
        let manifest = try JSONDecoder().decode(
            NodePackageManifest.self, from: Data(contentsOf: root.appending(path: "manifest.json")))
        guard let digest = manifest.clusterIdentity.nodePackageDigests[manifest.node]?.hex
        else { throw Failure.packageIdentity }
        let rank = Int(manifest.rank.rawValue)
        let projection = try await Projection(
            compiledModel: URL(fileURLWithPath: args[1], isDirectory: true),
            tensor: tensor, rank: rank, packageDigest: digest)

        var state: UInt64 = 0x47444e415558
        let activation: [[Float16]] = (0..<8).map { _ in
            (0..<2_560).map { _ in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                return Float16(Int(state >> 55) - 256) / 256
            }
        }
        let input = activation.map { $0 + $0 }
        let actual = try projection.project(input)
        let repeated = try projection.project(input)
        let partial = try projection.project([input[0]])
        let repeatedDeterministic = zip(actual.joined(), repeated.joined()).allSatisfy {
            $0.bitPattern == $1.bitPattern
        }
        let paddedPartialDeterministic = zip(actual[0], partial[0]).allSatisfy {
            $0.bitPattern == $1.bitPattern
        }
        guard repeatedDeterministic && paddedPartialDeterministic else { throw Failure.nonDeterministic }

        let placements = manifest.placements.filter { $0.tensor.rawValue == tensor }.sorted {
            ($0.logicalRange?.offset ?? 0) < ($1.logicalRange?.offset ?? 0)
        }
        let tolerance = ReferenceTolerance.fp16
        var covered = 0, mismatches = 0
        var largest: Float = 0
        for p in placements {
            let logicalCount = Int(p.logicalRange?.length ?? 0)
            guard p.authoritativeOwner == manifest.rank || p.physicalReplicas.contains(manifest.rank),
                p.logicalDimension == 0, p.shape.dimensions == [48, 2_560],
                p.logicalRange?.offset == UInt64(rank * 12 + covered),
                logicalCount > 0, logicalCount <= 12 - covered
            else { throw Failure.sourceExtent }
            let count = logicalCount * 40 * 68
            guard count <= p.payloadRange.length else { throw Failure.sourceExtent }
            let url = try PathContainment.resolveContainedFile(relativePath: p.payloadPath, under: root)
            let file = try FileHandle(forReadingFrom: url)
            defer { try? file.close() }
            try file.seek(toOffset: p.payloadRange.offset)
            guard let data = try file.read(upToCount: count), data.count == count
            else { throw Failure.sourceExtent }
            data.withUnsafeBytes { bytes in
                let tiles = bytes.bindMemory(to: UInt8.self)
                for local in 0..<logicalCount {
                    var dot = [Double](repeating: 0, count: 8)
                    for group in 0..<40 {
                        let base = (local * 40 + group) * 68
                        func bf16(_ offset: Int) -> Float {
                            Float(bitPattern: UInt32(tiles[offset]) << 16 | UInt32(tiles[offset + 1]) << 24)
                        }
                        let scale = bf16(base + 64), bias = bf16(base + 66)
                        for d in 0..<64 {
                            let weight = Double(Float(tiles[base + d]) * scale + bias)
                            for token in 0..<8 {
                                dot[token] += Double(activation[token][group * 64 + d]) * weight
                            }
                        }
                    }
                    for token in 0..<8 {
                        let outputRow = covered + local
                        let expected = Float(dot[token]), observed = Float(actual[token][outputRow])
                        let delta = abs(expected - observed)
                        largest = max(largest, delta)
                        if !delta.isFinite
                            || delta > tolerance.absolute + tolerance.relative * max(abs(expected), abs(observed))
                        {
                            mismatches += 1
                            if mismatches <= 16 {
                                FileHandle.standardError.write(
                                    Data(
                                        "mismatch token=\(token) row=\(outputRow) expected=\(expected) observed=\(observed) delta=\(delta)\n"
                                            .utf8))
                            }
                        }
                    }
                }
            }
            covered += logicalCount
        }
        guard covered == 12 else { throw Failure.sourceExtent }
        let report = Report(
            rank: rank, layer: layer, stage: stage, packageDigest: digest,
            neuralEngineOperations: projection.operationNames, comparedElements: 96,
            mismatches: mismatches, maxAbsoluteError: largest,
            repeatedDeterministic: repeatedDeterministic,
            paddedPartialDeterministic: paddedPartialDeterministic,
            toleranceAbsolute: tolerance.absolute, toleranceRelative: tolerance.relative)
        print(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))
        guard mismatches == 0 else { throw Failure.parity(mismatches) }
    }
}
