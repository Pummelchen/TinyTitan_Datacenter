import Foundation
import Metal

enum ProbeError: Error {
    case unavailable(String)
    case commandFailed
}

func require<T>(_ value: T?, _ name: String) throws -> T {
    guard let value else { throw ProbeError.unavailable(name) }
    return value
}

struct Measurement {
    let milliseconds: [Double]

    var median: Double { milliseconds.sorted()[milliseconds.count / 2] }
}

func jsonNumber(_ value: Double) -> String {
    String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), value)
}

let device = try require(MTLCreateSystemDefaultDevice(), "device")
let queue = try require(device.makeCommandQueue(), "queue")
let shader = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void copyFloat4(device const float4 *source [[buffer(0)]],
                           device float4 *destination [[buffer(1)]],
                           uint index [[thread_position_in_grid]]) {
        destination[index] = source[index];
    }
    """
let library = try device.makeLibrary(source: shader, options: nil)
let function = try require(library.makeFunction(name: "copyFloat4"), "function")
let pipeline = try device.makeComputePipelineState(function: function)
let bytes = 128 * 1024 * 1024
let source = try require(device.makeBuffer(length: bytes, options: .storageModeShared), "source")
let destination = try require(device.makeBuffer(length: bytes, options: .storageModeShared), "destination")
memset(source.contents(), 0x5a, bytes)
memset(destination.contents(), 0, bytes)
let elements = bytes / MemoryLayout<SIMD4<Float>>.stride
var bandwidth: [Double] = []
for iteration in 0..<30 {
    let command = try require(queue.makeCommandBuffer(), "command")
    let encoder = try require(command.makeComputeCommandEncoder(), "encoder")
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(source, offset: 0, index: 0)
    encoder.setBuffer(destination, offset: 0, index: 1)
    encoder.dispatchThreads(
        MTLSize(width: elements, height: 1, depth: 1),
        threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else { throw ProbeError.commandFailed }
    if iteration >= 10 {
        bandwidth.append(command.gpuEndTime - command.gpuStartTime)
    }
}
let copy = Measurement(milliseconds: bandwidth.map { $0 * 1000 })
let bytesPerSecond = Double(bytes * 2) / (copy.median / 1000)
var dispatchSamples: [Double] = []
for _ in 0..<200 {
    let start = CFAbsoluteTimeGetCurrent()
    let command = try require(queue.makeCommandBuffer(), "command")
    command.commit()
    command.waitUntilCompleted()
    guard command.status == .completed else { throw ProbeError.commandFailed }
    dispatchSamples.append((CFAbsoluteTimeGetCurrent() - start) * 1_000_000)
}
let dispatch = Measurement(milliseconds: dispatchSamples)
let minimum = try require(dispatchSamples.min(), "empty submit samples")
print("{")
print("  \"device\": \"\(device.name)\",")
print("  \"buffer_bytes_each\": \(bytes),")
print("  \"copy_iterations\": \(bandwidth.count),")
print("  \"copy_gib_per_second_median\": \(jsonNumber(bytesPerSecond / Double(1 << 30))),")
print("  \"copy_ms_median\": \(jsonNumber(copy.median)),")
print("  \"empty_submit_us_median\": \(jsonNumber(dispatch.median)),")
print("  \"empty_submit_us_min\": \(jsonNumber(minimum))")
print("}")
