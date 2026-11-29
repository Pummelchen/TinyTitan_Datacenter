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
guard args.count >= 3, let width = Int(args[2]) else {
    fatalError("Usage: ane_bench <compiled.mlmodelc> <width> [layers] [iterations]")
}
let layers = args.count > 3 ? Int(args[3])! : 4
let iterations = args.count > 4 ? Int(args[4])! : 2000
let configuration = MLModelConfiguration()
configuration.computeUnits = .cpuAndNeuralEngine
let model = try MLModel(contentsOf: URL(fileURLWithPath: args[1]), configuration: configuration)
let planSemaphore = DispatchSemaphore(value: 0)
var loadedPlan: MLComputePlan?
var planError: Error?
Task {
    do {
        loadedPlan = try await MLComputePlan.load(contentsOf: URL(fileURLWithPath: args[1]), configuration: configuration)
    } catch {
        planError = error
    }
    planSemaphore.signal()
}
planSemaphore.wait()
if let planError { throw planError }
var operationDevices: [String: String] = [:]
if let plan = loadedPlan, case .program(let program) = plan.modelStructure {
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
    guard let result = output.featureValue(for: "y")?.multiArrayValue else {
        fatalError("Missing y output")
    }
    outputChecksum = result[12345].doubleValue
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
