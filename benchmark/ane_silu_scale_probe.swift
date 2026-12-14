import CoreML
import Foundation

/// Node-only strict placement, determinism, and production-oracle qualification
/// for HC SiLU-scale with four hyper-connection streams.
@main
enum ANESiLUScaleQualification {
    enum Failure: Error {
        case usage
        case invalidModel(String)
        case unqualifiedOperation(String, String)
        case nonDeterministic
        case parity(Int)
    }

    struct Report: Encodable {
        let stage: String
        let shape: [Int]
        let neuralEngineOperations: [String]
        let comparedElements: Int
        let mismatches: Int
        let maxAbsoluteError: Float
        let repeatedDeterministic: Bool
        let paddedPartialDeterministic: Bool
        let toleranceAbsolute: Float
        let toleranceRelative: Float
    }

    final class Probe: @unchecked Sendable {
        let operationNames: [String]
        private let model: MLModel

        init(compiledModel: URL) async throws {
            let config = MLModelConfiguration()
            config.computeUnits = .cpuAndNeuralEngine
            let plan = try await MLComputePlan.load(contentsOf: compiledModel, configuration: config)
            guard case .program(let program) = plan.modelStructure,
                program.functions.count == 1, let main = program.functions["main"]
            else { throw Failure.invalidModel("main") }
            let expected = [
                (kind: "mul", output: "scale"),
                (kind: "mul", output: "neg"),
                (kind: "exp", output: "exp"),
                (kind: "add", output: "den"),
                (kind: "real_div", output: "y")
            ]
            var operations: [String] = []
            for op in main.block.operations {
                let kind = String(op.operatorName.split(separator: ".").last ?? "")
                if kind == "const" { continue }
                guard operations.count < expected.count else {
                    throw Failure.invalidModel("unexpected operation \(op.operatorName)")
                }
                let wanted = expected[operations.count]
                guard kind == wanted.kind, op.outputs.count == 1,
                    op.outputs[0].name == wanted.output
                else { throw Failure.invalidModel("operation graph at \(wanted.output)") }
                guard op.blocks.isEmpty, let usage = plan.deviceUsage(for: op)
                else { throw Failure.unqualifiedOperation(op.operatorName, "unknown") }
                guard case .neuralEngine = usage.preferred
                else {
                    throw Failure.unqualifiedOperation(
                        op.operatorName, String(describing: usage.preferred))
                }
                operations.append("\(op.operatorName):\(wanted.output)")
            }
            guard operations.count == expected.count else {
                throw Failure.invalidModel("incomplete operation graph")
            }
            let loaded = try MLModel(contentsOf: compiledModel, configuration: config)
            let desc = loaded.modelDescription
            guard let metadata = desc.metadata[.creatorDefinedKey] as? [String: String],
                metadata["ttdd.graph"] == "hcSiLUScale",
                metadata["ttdd.streams"] == "4",
                metadata["ttdd.shape"] == "128,320"
            else { throw Failure.invalidModel("probe identity") }
            func dims(_ feature: MLFeatureDescription?) -> [Int]? {
                guard let constraint = feature?.multiArrayConstraint,
                    constraint.dataType == .float16
                else { return nil }
                return constraint.shape.map(\.intValue)
            }
            guard dims(desc.inputDescriptionsByName["x"]) == [128, 320],
                dims(desc.outputDescriptionsByName["y"]) == [128, 320]
            else { throw Failure.invalidModel("shape or precision") }
            operationNames = operations
            model = loaded
        }

        func evaluate(_ input: [[Float16]]) throws -> [[Float16]] {
            guard (1...128).contains(input.count),
                input.allSatisfy({ $0.count == 320 && $0.allSatisfy(\.isFinite) })
            else { throw Failure.invalidModel("input") }
            let array = try MLMultiArray(shape: [128, 320], dataType: .float16)
            array.withUnsafeMutableBytes { bytes, strides in
                let values = bytes.bindMemory(to: Float16.self)
                for row in 0..<128 {
                    for column in 0..<320 {
                        values[row * strides[0] + column * strides[1]] =
                            row < input.count ? input[row][column] : Float16(0)
                    }
                }
            }
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "x": MLFeatureValue(multiArray: array)
            ])
            let result = try model.prediction(from: provider)
            guard let output = result.featureValue(for: "y")?.multiArrayValue,
                output.shape.map(\.intValue) == [128, 320], output.dataType == .float16
            else { throw Failure.invalidModel("output") }
            let rows: [[Float16]] = output.withUnsafeBytes { bytes in
                let strides = output.strides.map(\.intValue)
                let values = bytes.bindMemory(to: Float16.self)
                return (0..<input.count).map { row in
                    (0..<320).map { column in
                        values[row * strides[0] + column * strides[1]]
                    }
                }
            }
            guard rows.allSatisfy({ $0.allSatisfy(\.isFinite) })
            else { throw Failure.invalidModel("nonfinite output") }
            return rows
        }
    }

    static func main() async {
        do { try await qualify() } catch {
            FileHandle.standardError.write(Data("ANE HC SiLU-scale qualification failed: \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }

    static func qualify() async throws {
        let args = CommandLine.arguments
        guard args.count == 2 else { throw Failure.usage }
        let probe = try await Probe(compiledModel: URL(fileURLWithPath: args[1], isDirectory: true))
        var state: UInt64 = 0x484353494c55
        let input: [[Float16]] = (0..<128).map { _ in
            (0..<320).map { _ in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                return Float16(Int(state >> 55) - 256) / 256
            }
        }
        let actual = try probe.evaluate(input)
        let repeated = try probe.evaluate(input)
        let partial = try probe.evaluate([input[0]])
        let repeatedDeterministic = zip(actual.joined(), repeated.joined()).allSatisfy {
            $0.bitPattern == $1.bitPattern
        }
        let paddedPartialDeterministic = zip(actual[0], partial[0]).allSatisfy {
            $0.bitPattern == $1.bitPattern
        }
        guard repeatedDeterministic && paddedPartialDeterministic else {
            throw Failure.nonDeterministic
        }

        let tolerance = ReferenceTolerance.fp16
        var mismatches = 0
        var largest: Float = 0
        for row in 0..<128 {
            for column in 0..<320 {
                let scaled = Float(input[row][column]) * 0.25
                let expected = Float(Float16(scaled / (1 + exp(-scaled))))
                let observed = Float(actual[row][column])
                let delta = abs(expected - observed)
                largest = max(largest, delta)
                if !delta.isFinite
                    || delta > tolerance.absolute + tolerance.relative * max(abs(expected), abs(observed))
                {
                    mismatches += 1
                    if mismatches <= 16 {
                        FileHandle.standardError.write(
                            Data(
                                "mismatch row=\(row) column=\(column) expected=\(expected) observed=\(observed) delta=\(delta)\n".utf8))
                    }
                }
            }
        }
        let report = Report(
            stage: "hcSiLUScale", shape: [128, 320],
            neuralEngineOperations: probe.operationNames,
            comparedElements: 128 * 320, mismatches: mismatches,
            maxAbsoluteError: largest,
            repeatedDeterministic: repeatedDeterministic,
            paddedPartialDeterministic: paddedPartialDeterministic,
            toleranceAbsolute: tolerance.absolute, toleranceRelative: tolerance.relative)
        print(String(decoding: try JSONEncoder().encode(report), as: UTF8.self))
        guard mismatches == 0 else { throw Failure.parity(mismatches) }
    }
}
