import Core
import CoreML
import Foundation
import Package

/// Node-only ANE placement, determinism and numerical qualification for one
/// rank/layer/expert-local routed Q4 gate, up or down projection.
@main
enum ANERoutedExpertQualification {
    enum Failure: Error {
        case usage
        case packageIdentity
        case sourceExtent
        case invalidModel(String)
        case unqualifiedOperation(String, String)
        case nonDeterministic
        case parity(Int)
    }

    enum Stage: String, Encodable {
        case gate
        case up
        case down
    }

    struct Report: Encodable {
        let rank: Int
        let layer: Int
        let expert: Int
        let stage: Stage
        let channelStart: Int
        let channelCount: Int
        let packageDigest: String
        let payloadPath: String
        let payloadOffset: UInt64
        let rawRecordBytes: Int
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
        private let inputColumns: Int
        private let outputRows: Int

        init(
            compiledModel: URL,
            tensor: String,
            rank: Int,
            layer: Int,
            expert: Int,
            stage: Stage,
            channelStart: Int,
            channelCount: Int,
            packageDigest: String
        ) async throws {
            let sourceColumns = stage == .down ? channelCount : 2_560
            inputColumns = 2 * sourceColumns
            outputRows = stage == .down ? 2_560 : channelCount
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
                metadata["ttdd.layer"] == String(layer),
                metadata["ttdd.expert"] == String(expert),
                metadata["ttdd.stage"] == stage.rawValue,
                metadata["ttdd.channelStart"] == String(channelStart),
                metadata["ttdd.channelCount"] == String(channelCount),
                metadata["ttdd.batchSize"] == "8",
                metadata["ttdd.sourceTileBytes"] == "36",
                metadata["ttdd.weightEncoding"] == "q4-g64-bf16-affine-fp16-high-residual",
                metadata["ttdd.packageDigest"] == packageDigest
            else { throw Failure.invalidModel("package binding") }

            func dims(_ feature: MLFeatureDescription?) -> [Int]? {
                guard let constraint = feature?.multiArrayConstraint,
                    constraint.dataType == .float16
                else { return nil }
                return constraint.shape.map(\.intValue)
            }
            guard dims(desc.inputDescriptionsByName["hidden"]) == [8, inputColumns],
                dims(desc.outputDescriptionsByName["query_gate"]) == [8, outputRows]
            else { throw Failure.invalidModel("projection dimensions") }
            operationNames = operations
            model = loaded
        }

        func project(_ hidden: [[Float16]]) throws -> [[Float16]] {
            guard (1...8).contains(hidden.count),
                hidden.allSatisfy({ $0.count == inputColumns && $0.allSatisfy(\.isFinite) })
            else { throw Failure.invalidModel("input") }
            let input = try MLMultiArray(
                shape: [NSNumber(value: 8), NSNumber(value: inputColumns)], dataType: .float16)
            input.withUnsafeMutableBytes { bytes, strides in
                let values = bytes.bindMemory(to: Float16.self)
                for row in 0..<8 {
                    for column in 0..<inputColumns {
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
                output.shape.map(\.intValue) == [8, outputRows], output.dataType == .float16
            else { throw Failure.invalidModel("output") }
            let rows: [[Float16]] = output.withUnsafeBytes { bytes in
                let strides = output.strides.map(\.intValue)
                let values = bytes.bindMemory(to: Float16.self)
                return (0..<hidden.count).map { token in
                    (0..<outputRows).map { row in
                        values[token * strides[0] + row * strides[1]]
                    }
                }
            }
            guard rows.allSatisfy({ $0.allSatisfy(\.isFinite) })
            else { throw Failure.invalidModel("nonfinite output") }
            return rows
        }
    }

    static func channelCount(layer: Int, expert: Int, rank: Int) -> Int {
        let rotation = (layer + expert) % 4
        return (rank - rotation + 4) % 4 < 2 ? 192 : 128
    }

    static func channelStart(layer: Int, expert: Int, rank: Int) -> Int {
        (0..<rank).reduce(0) { $0 + channelCount(layer: layer, expert: expert, rank: $1) }
    }

    static func recordByteCounts(channels: Int) -> (gateUp: Int, down: Int, raw: Int, aligned: Int) {
        let gateUp = channels * 2 * 40 * 36
        let down = 2_560 * (channels / 64) * 36
        let raw = gateUp + down
        let aligned = ((raw + 16_383) / 16_384) * 16_384
        return (gateUp, down, raw, aligned)
    }

    static func main() async {
        do { try await qualify() } catch {
            FileHandle.standardError.write(
                Data(
                    "ANE routed-expert qualification failed: \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func qualify() async throws {
        let args = CommandLine.arguments
        guard args.count == 6, let layer = Int(args[3]), (0..<48).contains(layer),
            let expert = Int(args[4]), (0..<512).contains(expert),
            let stage = Stage(rawValue: args[5])
        else { throw Failure.usage }
        let root = URL(fileURLWithPath: args[2], isDirectory: true)
        let manifest = try JSONDecoder().decode(
            NodePackageManifest.self,
            from: Data(contentsOf: root.appending(path: "manifest.json")))
        guard manifest.formatVersion == NodePackageManifest.currentFormatVersion,
            let digest = manifest.clusterIdentity.nodePackageDigests[manifest.node]?.hex,
            digest.count == 64
        else { throw Failure.packageIdentity }
        let rank = Int(manifest.rank.rawValue)
        let channels = channelCount(layer: layer, expert: expert, rank: rank)
        let start = channelStart(layer: layer, expert: expert, rank: rank)
        let tensor = "routed.layer.\(layer).expert.\(expert)"
        let projection = try await Projection(
            compiledModel: URL(fileURLWithPath: args[1], isDirectory: true),
            tensor: tensor, rank: rank, layer: layer, expert: expert, stage: stage,
            channelStart: start, channelCount: channels, packageDigest: digest)

        let sourceColumns = stage == .down ? channels : 2_560
        var state: UInt64 = 0x51344558
        let activation: [[Float16]] = (0..<8).map { _ in
            (0..<sourceColumns).map { _ in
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
        guard repeatedDeterministic && paddedPartialDeterministic
        else { throw Failure.nonDeterministic }

        let placements = manifest.placements.filter { $0.tensor.rawValue == tensor }
        guard placements.count == 1, let placement = placements.first,
            placement.shape.dimensions == [640, 2_560], placement.logicalDimension == 0,
            placement.logicalRange?.offset == UInt64(start),
            placement.logicalRange?.length == UInt64(channels),
            placement.authoritativeOwner == manifest.rank
                || placement.physicalReplicas.contains(manifest.rank)
        else { throw Failure.sourceExtent }
        let counts = recordByteCounts(channels: channels)
        guard placement.payloadRange.offset.isMultiple(of: 16_384),
            placement.payloadRange.length == UInt64(counts.aligned)
        else { throw Failure.sourceExtent }
        let url = try PathContainment.resolveContainedFile(
            relativePath: placement.payloadPath, under: root)
        let file = try FileHandle(forReadingFrom: url)
        defer { try? file.close() }
        try file.seek(toOffset: placement.payloadRange.offset)
        guard let data = try file.read(upToCount: counts.aligned), data.count == counts.aligned,
            data[counts.raw...].allSatisfy({ $0 == 0 })
        else { throw Failure.sourceExtent }

        let outputRows = stage == .down ? 2_560 : channels
        let groups = sourceColumns / 64
        let tolerance = ReferenceTolerance.fp16
        var mismatches = 0
        var largest: Float = 0
        data.withUnsafeBytes { bytes in
            let tiles = bytes.bindMemory(to: UInt8.self)
            for row in 0..<outputRows {
                var dot = [Double](repeating: 0, count: 8)
                for group in 0..<groups {
                    let base: Int
                    switch stage {
                    case .gate:
                        base = (row * 2 * 40 + group) * 36
                    case .up:
                        base = ((row * 2 + 1) * 40 + group) * 36
                    case .down:
                        base = counts.gateUp + (row * groups + group) * 36
                    }
                    func bf16(_ offset: Int) -> Float {
                        Float(
                            bitPattern: UInt32(tiles[offset]) << 16
                                | UInt32(tiles[offset + 1]) << 24)
                    }
                    let scale = bf16(base + 32)
                    let bias = bf16(base + 34)
                    for d in 0..<64 {
                        let packed = tiles[base + d / 2]
                        let q = d % 2 == 0 ? packed & 0x0F : packed >> 4
                        let weight = Double(Float(q) * scale + bias)
                        for token in 0..<8 {
                            dot[token] += Double(activation[token][group * 64 + d]) * weight
                        }
                    }
                }
                for token in 0..<8 {
                    let expected = Float(dot[token])
                    let observed = Float(actual[token][row])
                    let delta = abs(expected - observed)
                    largest = max(largest, delta)
                    if !delta.isFinite
                        || delta > tolerance.absolute
                            + tolerance.relative * max(abs(expected), abs(observed))
                    {
                        mismatches += 1
                        if mismatches <= 16 {
                            FileHandle.standardError.write(
                                Data(
                                    "mismatch token=\(token) row=\(row) expected=\(expected) observed=\(observed) delta=\(delta)\n".utf8))
                        }
                    }
                }
            }
        }
        let report = Report(
            rank: rank, layer: layer, expert: expert, stage: stage,
            channelStart: start, channelCount: channels, packageDigest: digest,
            payloadPath: placement.payloadPath.rawValue,
            payloadOffset: placement.payloadRange.offset, rawRecordBytes: counts.raw,
            neuralEngineOperations: projection.operationNames,
            comparedElements: 8 * outputRows, mismatches: mismatches, maxAbsoluteError: largest,
            repeatedDeterministic: repeatedDeterministic,
            paddedPartialDeterministic: paddedPartialDeterministic,
            toleranceAbsolute: tolerance.absolute, toleranceRelative: tolerance.relative)
        print(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))
        guard mismatches == 0 else { throw Failure.parity(mismatches) }
    }
}
