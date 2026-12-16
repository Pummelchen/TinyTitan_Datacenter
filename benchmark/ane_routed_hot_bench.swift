import CoreML
import Foundation
import Dispatch

struct RoutedHotANEReport: Codable {
    let model: String
    let expert: Int?
    let stage: String?
    let batchSize: Int
    let inputColumns: Int
    let outputRows: Int
    let loadMilliseconds: Double
    let firstPredictionMilliseconds: Double
    let medianMilliseconds: Double
    let meanMilliseconds: Double
    let p95Milliseconds: Double
    let iterations: Int
}

func milliseconds(_ nanoseconds: UInt64) -> Double {
    Double(nanoseconds) / 1_000_000.0
}

func quantile(_ values: [Double], _ fraction: Double) -> Double {
    let ordered = values.sorted()
    return ordered[Int(fraction * Double(ordered.count - 1))]
}

let args = CommandLine.arguments
guard args.count >= 2 else {
    fputs("usage: ane_routed_hot_bench <model-dir> [iterations]\n", stderr)
    exit(2)
}
let directory = URL(fileURLWithPath: args[1], isDirectory: true)
let iterations = args.count >= 3 ? Int(args[2]) ?? 100 : 100
guard iterations > 0 else {
    fputs("iterations must be positive\n", stderr)
    exit(2)
}
let files = try FileManager.default.contentsOfDirectory(
    at: directory, includingPropertiesForKeys: nil
).filter { $0.pathExtension == "mlmodelc" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
guard !files.isEmpty else {
    fputs("no .mlmodelc models found\n", stderr)
    exit(2)
}

let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
for file in files {
    autoreleasepool {
        do {
            let configuration = MLModelConfiguration()
            configuration.computeUnits = .cpuAndNeuralEngine

            let loadStart = DispatchTime.now().uptimeNanoseconds
            let model = try MLModel(contentsOf: file, configuration: configuration)
            let loadMilliseconds = milliseconds(
                DispatchTime.now().uptimeNanoseconds - loadStart)

            let description = model.modelDescription
            guard let input = description.inputDescriptionsByName["hidden"]?
                    .multiArrayConstraint,
                let output = description.outputDescriptionsByName["query_gate"]?
                    .multiArrayConstraint,
                input.shape.count == 2, output.shape.count == 2,
                input.dataType == .float16, output.dataType == .float16
            else {
                throw NSError(
                    domain: "RoutedHotANEBench", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "unexpected model schema"])
            }
            let batchSize = input.shape[0].intValue
            let inputColumns = input.shape[1].intValue
            let outputRows = output.shape[1].intValue

            let inputArray = try MLMultiArray(
                shape: [NSNumber(value: batchSize), NSNumber(value: inputColumns)],
                dataType: .float16)
            let values = inputArray.dataPointer.bindMemory(
                to: Float16.self, capacity: inputArray.count)
            var state: UInt64 = 0x9E3779B97F4A7C15
            for index in 0..<inputArray.count {
                state = state &* 6364136223846793005 &+ 1442695040888963407
                values[index] = Float16(Double(state >> 56) / 512.0 - 0.25)
            }
            let provider = try MLDictionaryFeatureProvider(dictionary: [
                "hidden": MLFeatureValue(multiArray: inputArray)
            ])

            let firstStart = DispatchTime.now().uptimeNanoseconds
            _ = try model.prediction(from: provider)
            let firstMilliseconds = milliseconds(
                DispatchTime.now().uptimeNanoseconds - firstStart)
            for _ in 0..<5 {
                _ = try model.prediction(from: provider)
            }

            var samples: [Double] = []
            samples.reserveCapacity(iterations)
            for _ in 0..<iterations {
                let start = DispatchTime.now().uptimeNanoseconds
                _ = try model.prediction(from: provider)
                samples.append(milliseconds(DispatchTime.now().uptimeNanoseconds - start))
            }
            let mean = samples.reduce(0, +) / Double(samples.count)
            let metadata = description.metadata[.creatorDefinedKey] as? [String: String]
            let report = RoutedHotANEReport(
                model: file.lastPathComponent,
                expert: metadata?["ttdd.expert"].flatMap(Int.init),
                stage: metadata?["ttdd.stage"],
                batchSize: batchSize,
                inputColumns: inputColumns,
                outputRows: outputRows,
                loadMilliseconds: loadMilliseconds,
                firstPredictionMilliseconds: firstMilliseconds,
                medianMilliseconds: quantile(samples, 0.5),
                meanMilliseconds: mean,
                p95Milliseconds: quantile(samples, 0.95),
                iterations: iterations)
            let data = try encoder.encode(report)
            print(String(decoding: data, as: UTF8.self))
            fflush(stdout)
        } catch {
            fputs("\(file.lastPathComponent): \(error)\n", stderr)
            exit(1)
        }
    }
}
