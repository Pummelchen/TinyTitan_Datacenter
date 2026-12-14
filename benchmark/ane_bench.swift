import Foundation
import CoreML

func percentile(_ values: [Double], _ fraction: Double) -> Double {
    let ordered = values.sorted()
    return ordered[Int(fraction * Double(ordered.count - 1))]
}
func number(_ value: Double) -> String {
    String(format: "%.9f", locale: Locale(identifier: "en_US_POSIX"), value)
}

let args = CommandLine.arguments
guard (3...5).contains(args.count), let width = Int(args[2]), width > 0,
    width <= (Int.max / 2) / width,
    let layers = Int(args.count > 3 ? args[3] : "4"), layers > 0,
    let iterations = Int(args.count > 4 ? args[4] : "2000"),
    (1...(Int.max - 20)).contains(iterations)
else {
    FileHandle.standardError.write(Data("Usage: ane_bench <compiled.mlmodelc> <width> [layers] [iterations]\n".utf8))
    exit(2)
}
let configuration = MLModelConfiguration()
configuration.computeUnits = .cpuAndNeuralEngine
let model = try MLModel(contentsOf: URL(fileURLWithPath: args[1]), configuration: configuration)
let plan = try await MLComputePlan.load(contentsOf: URL(fileURLWithPath: args[1]), configuration: configuration)
var operationDevices: [String: String] = [:]
if case .program(let program) = plan.modelStructure {
    for operation in program.functions["main"]?.block.operations ?? [] {
        if let usage = plan.deviceUsage(for: operation) {
            let output = operation.outputs.first?.name ?? operation.operatorName
            operationDevices["\(operation.operatorName):\(output)"] = String(describing: usage.preferred)
        }
    }
}
let deviceJSON = try JSONSerialization.data(withJSONObject: operationDevices, options: [.sortedKeys])
let input = try MLMultiArray(shape: [NSNumber(value: width), NSNumber(value: width)], dataType: .float16)
for index in 0..<(width * width) {
    input[index] = NSNumber(value: Float((index % 127) + 1) * 0.0001)
}
let options = MLPredictionOptions()
let provider = try MLDictionaryFeatureProvider(dictionary: ["x": MLFeatureValue(multiArray: input)])
var outputChecksum = 0.0
var samples: [Double] = []
for iteration in 0..<(iterations + 20) {
    let start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW)
    let output = try model.prediction(from: provider, options: options)
    let elapsed = Double(clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start) / 1e6
    guard let result = output.featureValue(for: "y")?.multiArrayValue, result.count >= 1 else {
        throw CocoaError(.coderValueNotFound)
    }
    outputChecksum = result[min(12345, result.count - 1)].doubleValue
    if iteration >= 20 { samples.append(elapsed) }
}
let median = percentile(samples, 0.5)
let operations = Double(layers) * 2.0 * Double(width) * Double(width) * Double(width)
print("{")
print("  \"compute_units\": \"cpuAndNeuralEngine\",")
print("  \"width\": \(width),")
print("  \"layers\": \(layers),")
print("  \"iterations\": \(iterations),")
print("  \"prediction_ms_median\": \(number(median)),")
print("  \"prediction_ms_p95\": \(number(percentile(samples, 0.95))),")
print("  \"prediction_ms_p99\": \(number(percentile(samples, 0.99))),")
print("  \"matmul_tops_median\": \(number(operations / (median / 1000) / 1e12)),")
print("  \"operation_devices\": \(String(decoding: deviceJSON, as: UTF8.self)),")
print("  \"output_checksum\": \(number(outputChecksum))")
print("}")
