import Foundation
import Accelerate

func now() -> UInt64 { clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) }
func percentile(_ values: [Double], _ fraction: Double) -> Double {
    let ordered = values.sorted()
    return ordered[Int(fraction * Double(ordered.count - 1))]
}
func number(_ value: Double) -> String {
    String(format: "%.6f", locale: Locale(identifier: "en_US_POSIX"), value)
}

let copyBytes = 256 * 1024 * 1024
let source = UnsafeMutableRawPointer.allocate(byteCount: copyBytes, alignment: 16_384)
let destination = UnsafeMutableRawPointer.allocate(byteCount: copyBytes, alignment: 16_384)
source.initializeMemory(as: UInt8.self, repeating: 0x5a, count: copyBytes)
destination.initializeMemory(as: UInt8.self, repeating: 0, count: copyBytes)
var copySamples: [Double] = []
for iteration in 0..<25 {
    let start = now()
    memcpy(destination, source, copyBytes)
    let elapsed = Double(now() - start) / 1e9
    if iteration >= 5 { copySamples.append(elapsed) }
}
let copyMedian = percentile(copySamples, 0.5)
let copyRate = Double(copyBytes * 2) / copyMedian / Double(1 << 30)
let copyChecksum = destination.load(as: UInt64.self)
source.deallocate()
destination.deallocate()

let vectorCount = 32 * 1024 * 1024
let a = UnsafeMutablePointer<Float>.allocate(capacity: vectorCount)
let b = UnsafeMutablePointer<Float>.allocate(capacity: vectorCount)
for i in 0..<vectorCount {
    a[i] = Float((i % 127) + 1) * 0.001
    b[i] = Float((i % 61) + 1) * 0.002
}
var dot: Float = 0
var dotSamples: [Double] = []
for iteration in 0..<15 {
    let start = now()
    vDSP_dotpr(a, 1, b, 1, &dot, vDSP_Length(vectorCount))
    let elapsed = Double(now() - start) / 1e9
    if iteration >= 3 { dotSamples.append(elapsed) }
}
let dotMedian = percentile(dotSamples, 0.5)
let dotGFLOPS = Double(vectorCount * 2) / dotMedian / 1e9
a.deallocate()
b.deallocate()

let n = 1024
let elements = n * n
let matrixA = UnsafeMutablePointer<Float>.allocate(capacity: elements)
let matrixB = UnsafeMutablePointer<Float>.allocate(capacity: elements)
let matrixC = UnsafeMutablePointer<Float>.allocate(capacity: elements)
for i in 0..<elements {
    matrixA[i] = Float((i % 113) + 1) * 0.0001
    matrixB[i] = Float((i % 109) + 1) * 0.0002
}
var gemmSamples: [Double] = []
for iteration in 0..<12 {
    let start = now()
    vDSP_mmul(matrixA, 1, matrixB, 1, matrixC, 1, 1024, 1024, 1024)
    let elapsed = Double(now() - start) / 1e9
    if iteration >= 2 { gemmSamples.append(elapsed) }
}
let gemmMedian = percentile(gemmSamples, 0.5)
let gemmGFLOPS = 2.0 * Double(n) * Double(n) * Double(n) / gemmMedian / 1e9
let gemmChecksum = matrixC[12345]
matrixA.deallocate()
matrixB.deallocate()
matrixC.deallocate()

print("{")
print("  \"ram_copy_bytes_each\": \(copyBytes),")
print("  \"ram_copy_gib_per_second_median\": \(number(copyRate)),")
print("  \"ram_copy_ms_median\": \(number(copyMedian * 1000)),")
print("  \"ram_copy_checksum\": \(copyChecksum),")
print("  \"vdsp_float_elements\": \(vectorCount),")
print("  \"vdsp_dot_gflops_median\": \(number(dotGFLOPS)),")
print("  \"vdsp_dot_checksum\": \(number(Double(dot))),")
print("  \"sgemm_shape\": \"1024x1024x1024\",")
print("  \"sgemm_gflops_median\": \(number(gemmGFLOPS)),")
print("  \"sgemm_ms_median\": \(number(gemmMedian * 1000)),")
print("  \"sgemm_checksum\": \(number(Double(gemmChecksum)))")
print("}")
