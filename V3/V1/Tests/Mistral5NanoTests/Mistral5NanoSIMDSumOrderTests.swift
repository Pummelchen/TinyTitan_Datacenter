import Foundation
import Metal
import XCTest
@testable import MetalBackend

final class Mistral5NanoSIMDSumOrderTests: XCTestCase {
    func testPreciseAddCompilesWhenAvailable() throws {
        let context = try MetalContext()
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void test(device const float* a [[buffer(0)]], device float* b [[buffer(1)]]) {
            float x = precise::fma(1.0f, a[0], a[1]);
            float y = precise::fma(1.0f, x, a[2]);
            b[0] = y;
        }
        """
        do {
            _ = try context.device.makeLibrary(source: source, options: nil)
            print("PRECISE_FMA compiles")
        } catch {
            print("PRECISE_FMA failed: \(error)")
        }
    }

    func testSIMDSumOrderWhenAvailable() throws {
        let context = try MetalContext()
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void simdsum_test(device const float* v [[buffer(0)]], device float* out [[buffer(1)]], uint lane [[thread_index_in_simdgroup]]) {
            float s = simd_sum(v[lane]);
            if (lane == 0) out[0] = s;
        }
        """
        let library = try context.device.makeLibrary(source: source, options: nil)
        let pipeline = try context.device.makeComputePipelineState(
            function: library.makeFunction(name: "simdsum_test")!)
        let values: [Float] = [
            1, 1e-8, -1e-8, 1e8, -1e8, 3.1, 0.0001, 7.7,
            2, 1e-7, -1e-7, 1e9, -1e9, 5.5, 0.5, 9.9,
            4, 1e-6, -1e-6, 1e10, -1e10, 6.6, 0.25, 8.8,
            8, 1e-5, -1e-5, 1e11, -1e11, 7.7, 0.125, 10.1
        ]
        let input = context.device.makeBuffer(
            bytes: values, length: values.count * 4, options: .storageModeShared)!
        let output = context.device.makeBuffer(
            length: 4, options: .storageModeShared)!
        let command = context.commandQueue.makeCommandBuffer()!
        let encoder = command.makeComputeCommandEncoder()!
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding(); command.commit(); command.waitUntilCompleted()
        let actual = output.contents().load(as: Float.self)
        func bits(_ f: Float) -> UInt32 { f.bitPattern }
        var sequential = Float(0)
        for value in values { sequential += value }
        func pairwiseBalanced() -> Float {
            var arr = values
            while arr.count > 1 {
                var next: [Float] = []
                var i = 0
                while i < arr.count {
                    next.append(i + 1 < arr.count ? arr[i] + arr[i + 1] : arr[i])
                    i += 2
                }
                arr = next
            }
            return arr[0]
        }
        func tree(offsets: [Int]) -> Float {
            var arr = values
            for o in offsets {
                for i in 0..<o { arr[i] = arr[i] + arr[i + o] }
            }
            return arr[0]
        }
        let descending = tree(offsets: [16, 8, 4, 2, 1])
        let ascending = tree(offsets: [1, 2, 4, 8, 16])
        print("SIMDSUM actual=\(bits(actual)) seq=\(bits(sequential)) pair=\(bits(pairwiseBalanced())) desc=\(bits(descending)) asc=\(bits(ascending))")
        print("SIMDSUM values actual=\(actual) seq=\(sequential) pair=\(pairwiseBalanced()) desc=\(descending) asc=\(ascending)")
    }
}
