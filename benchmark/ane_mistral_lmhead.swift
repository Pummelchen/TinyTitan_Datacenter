import CoreML
import Foundation

@main
struct ANEMistralLMHeadBench {
    static func main() async {
        do {
            try await run()
        } catch {
            FileHandle.standardError.write(Data("ANE Mistral LM-head benchmark failed: \(error)\n".utf8))
            exit(1)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count == 3, let iterations = Int(args[2]), iterations > 0 else {
            throw NSError(domain: "usage", code: 1, userInfo: [NSLocalizedDescriptionKey: "usage: ane_mistral_lmhead <compiled.mlmodelc> <iterations>"])
        }
        let modelURL = URL(fileURLWithPath: args[1], isDirectory: true)
        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: configuration)
        guard case .program(let program) = plan.modelStructure,
            let main = program.functions["main"]
        else { throw NSError(domain: "model", code: 1) }
        var operationDevices: [[String: String]] = []
        for operation in main.block.operations {
            let kind = String(operation.operatorName.split(separator: ".").last ?? "")
            if kind == "const" || kind == "constexpr_blockwise_shift_scale" { continue }
            guard operation.blocks.isEmpty,
                let usage = plan.deviceUsage(for: operation)
            else { throw NSError(domain: "placement", code: 1) }
            guard case .neuralEngine = usage.preferred else {
                throw NSError(domain: "placement", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(operation.operatorName) preferred \(usage.preferred)"])
            }
            operationDevices.append(["operator": operation.operatorName, "preferred": String(describing: usage.preferred)])
        }
        let model = try MLModel(contentsOf: modelURL, configuration: configuration)
        guard let inputName = model.modelDescription.inputDescriptionsByName.keys.first,
            let outputName = model.modelDescription.outputDescriptionsByName.keys.first,
            let inputConstraint = model.modelDescription
                .inputDescriptionsByName[inputName]?.multiArrayConstraint,
            let outputConstraint = model.modelDescription
                .outputDescriptionsByName[outputName]?.multiArrayConstraint,
            inputConstraint.dataType == .float16,
            outputConstraint.dataType == .float16,
            inputConstraint.shape.count == 2,
            outputConstraint.shape.count == 2
        else { throw NSError(domain: "shape", code: 1) }
        let batch = inputConstraint.shape[0].intValue
        let cols = inputConstraint.shape[1].intValue
        let rows = outputConstraint.shape[1].intValue
        guard batch > 0, cols > 0, rows > 0,
            outputConstraint.shape[0].intValue == batch
        else { throw NSError(domain: "shape", code: 1) }
        let input = try MLMultiArray(
            shape: [NSNumber(value: batch), NSNumber(value: cols)],
            dataType: .float16)
        for row in 0..<batch {
            for col in 0..<cols {
                let value = Float(((col * 37) % 101) - 50) / 97.0
                input[row * cols + col] = NSNumber(value: value)
            }
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: input)])
        let warmup = try await model.prediction(from: provider)
        guard let warmupOut = warmup.featureValue(for: outputName)?.multiArrayValue,
            warmupOut.shape.map(\.intValue) == [batch, rows],
            warmupOut.dataType == .float16,
            warmupOut.count == batch * rows
        else { throw NSError(domain: "output", code: 1) }
        var samples: [Double] = []
        var bestIndex = 0
        var bestValue = -Float.infinity
        var checksum: Double = 0
        for iteration in 0..<iterations {
            let start = Date()
            let prediction = try await model.prediction(from: provider)
            let elapsed = Date().timeIntervalSince(start) * 1000
            guard let output = prediction.featureValue(for: outputName)?.multiArrayValue else {
                throw NSError(domain: "output", code: 1)
            }
            if iteration == iterations - 1 {
                for index in 0..<(batch * rows) {
                    let value = output[index].floatValue
                    checksum += Double(value)
                    if value > bestValue {
                        bestValue = value
                        bestIndex = index % rows
                    }
                }
            }
            samples.append(elapsed)
        }
        let ordered = samples.sorted()
        let median = ordered[ordered.count / 2]
        let report: [String: Any] = [
            "iterations": iterations,
            "median_ms": median,
            "p95_ms": ordered[Int(Double(ordered.count - 1) * 0.95)],
            "min_ms": ordered.first!,
            "max_ms": ordered.last!,
            "all_operations_neural_engine": true,
            "operations": operationDevices,
            "batch": batch,
            "output_rows": rows,
            "output_columns": cols,
            "median_ms_per_batch_token": median / Double(batch),
            "best_index": bestIndex,
            "best_value": Double(bestValue),
            "checksum": checksum,
        ]
        let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }
}
