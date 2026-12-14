import Foundation
import CoreML

enum BenchmarkError: Error {
    case invalidModel(String)
    case unqualifiedOperation(String, String)
}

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
let modelURL = URL(fileURLWithPath: args[1], isDirectory: true)
let configuration = MLModelConfiguration()
configuration.computeUnits = .cpuAndNeuralEngine
let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: configuration)
guard case .program(let program) = plan.modelStructure,
    let main = program.functions["main"]
else {
    throw BenchmarkError.invalidModel("expected an ML Program main function")
}
var operationDevices: [String: String] = [:]
var operationCount = 0
var matmulCount = 0
for operation in main.block.operations {
    let kind = String(operation.operatorName.split(separator: ".").last ?? "")
    if kind == "const" || kind == "constexpr_blockwise_shift_scale" { continue }
    guard operation.blocks.isEmpty else {
        throw BenchmarkError.invalidModel("unexpected nested operation \(operation.operatorName)")
    }
    guard let usage = plan.deviceUsage(for: operation) else {
        throw BenchmarkError.unqualifiedOperation(operation.operatorName, "unknown")
    }
    guard case .neuralEngine = usage.preferred else {
        throw BenchmarkError.unqualifiedOperation(
            operation.operatorName, String(describing: usage.preferred))
    }
    let output = operation.outputs.first?.name ?? operation.operatorName
    operationDevices["\(operation.operatorName):\(output)"] = String(describing: usage.preferred)
    operationCount += 1
    if kind == "matmul" || kind == "linear" { matmulCount += 1 }
}
guard operationCount > 0 else {
    throw BenchmarkError.invalidModel("no executable operations in the compute plan")
}
guard matmulCount == layers else {
    throw BenchmarkError.invalidModel(
        "model has \(matmulCount) matmul operations, but \(layers) were requested")
}
let model = try MLModel(contentsOf: modelURL, configuration: configuration)
func multiArrayDescription(
    _ feature: MLFeatureDescription?
) -> (shape: [Int], dataType: MLMultiArrayDataType)? {
    guard let constraint = feature?.multiArrayConstraint else { return nil }
    return (constraint.shape.map(\.intValue), constraint.dataType)
}
guard let inputDescription = multiArrayDescription(model.modelDescription.inputDescriptionsByName["x"]),
    let outputDescription = multiArrayDescription(model.modelDescription.outputDescriptionsByName["y"]),
    inputDescription.shape == [width, width], inputDescription.dataType == .float16,
    outputDescription.shape == [width, width], outputDescription.dataType == .float16
else {
    throw BenchmarkError.invalidModel("model x/y must be FP16 [width, width]")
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
    guard let result = output.featureValue(for: "y")?.multiArrayValue,
        result.shape.map(\.intValue) == [width, width], result.dataType == .float16,
        result.count == width * width
    else {
        throw BenchmarkError.invalidModel("prediction returned an unexpected y tensor")
    }
    let value = result[min(12345, result.count - 1)].doubleValue
    guard value.isFinite else {
        throw BenchmarkError.invalidModel("prediction returned a non-finite value")
    }
    outputChecksum = value
    if iteration >= 20 { samples.append(elapsed) }
}
let median = percentile(samples, 0.5)
// FLOPs come from the qualified graph (one matmul per validated layer), not
// solely from the command-line layer request.
let operations = Double(matmulCount) * 2.0 * Double(width) * Double(width) * Double(width)
print("{")
print("  \"compute_units\": \"cpuAndNeuralEngine\",")
print("  \"width\": \(width),")
print("  \"layers\": \(matmulCount),")
print("  \"operations\": \(operationCount),")
print("  \"iterations\": \(iterations),")
print("  \"prediction_ms_median\": \(number(median)),")
print("  \"prediction_ms_p95\": \(number(percentile(samples, 0.95))),")
print("  \"prediction_ms_p99\": \(number(percentile(samples, 0.99))),")
print("  \"matmul_tops_median\": \(number(operations / (median / 1000) / 1e12)),")
print("  \"all_operations_neural_engine\": true,")
print("  \"operation_devices\": \(String(decoding: deviceJSON, as: UTF8.self)),")
print("  \"output_checksum\": \(number(outputChecksum))")
print("}")
