import Foundation
import Metal
import TTDDv3
import XCTest

final class V3CPUWideParityTests: XCTestCase {
    private func bf16(_ x: Float) -> UInt16 {
        let bits = x.bitPattern
        let lsb = (bits >> 16) & 1
        return UInt16((bits &+ 0x7FFF &+ lsb) >> 16)
    }

    private func makeU16(_ device: MTLDevice, _ count: Int, _ seed: UInt32, scale: Float = 1.0) -> MTLBuffer {
        let b = device.makeBuffer(length: count * 2, options: .storageModeShared)!
        let p = b.contents().assumingMemoryBound(to: UInt16.self)
        var r = seed
        for i in 0..<count {
            r = r &* 1_664_525 &+ 1_013_904_223
            let v = ((Float(Int(r >> 16) % 2001) - 1000) / 1000.0) * scale
            p[i] = bf16(v)
        }
        return b
    }

    func testCPUWideKernelsMatchGPU() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let exec = try V2MacroBlockExecutor(device: device)
        let dbgSrc = """
        #include <metal_stdlib>
        using namespace metal;
        inline float bf2f(ushort b){ return as_type<float>(uint(b) << 16); }
        inline ushort f2bf(float v){ uint bits=as_type<uint>(v); if((bits&0x7FFFFFFFu)>0x7F800000u){return ushort((bits>>16)|0x0040u);} uint lsb=(bits>>16)&1u; return ushort((bits+0x7FFFu+lsb)>>16); }
        kernel void dbg_norm(device const ushort* streams [[buffer(0)]], device const ushort* rl [[buffer(1)]], device const ushort* out [[buffer(2)]], device float* dbg [[buffer(3)]], constant uint& tokens [[buffer(4)]], uint token [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
            if (token >= tokens || lane >= 32u) return;
            float factors[3];
            for (uint s=0u;s<3u;++s){ float logit=bf2f(rl[s]); factors[s]=bf2f(f2bf(1.0f/(1.0f+precise::exp(-logit)))); }
            const uint base = token * 3u * 3072u;
            float sum = 0.0f;
            for (uint col=lane; col<3072u; col+=32u) {
                float mix=0.0f;
                for (uint s=0u;s<3u;++s) mix=fma(factors[s],bf2f(streams[base+s*3072u+col]),mix);
                const float r=bf2f(f2bf(mix));
                sum=fma(r,r,sum);
            }
            float ssum=simd_sum(sum);
            const float inv=rsqrt(ssum*(1.0f/3072.0f)+1e-5f);
            if (lane==0u) { dbg[token*2u]=ssum; dbg[token*2u+1u]=inv; }
        }
        """
        let dbgLib = try device.makeLibrary(source: dbgSrc, options: nil)
        let dbgPSO = try device.makeComputePipelineState(function: dbgLib.makeFunction(name: "dbg_norm")!)
        let streamScales: [Float] = [1.0, 8.0, 0.05, 60.0, 1e-3]
        let logitScales: [Float] = [1.0, 6.0, 20.0, 60.0]
        for caseIdx in 0..<80 {
          let M = caseIdx % 2 == 0 ? 1 : 4
          for M in [M] {
            let H = 3_072
            let scale: Float = streamScales[caseIdx % streamScales.count]
            let logitScale: Float = logitScales[(caseIdx / 2) % logitScales.count]
            let seedBase = UInt32(0x1234 &+ caseIdx * 7919)
            let streams = makeU16(device, M * 3 * H, seedBase, scale: scale)
            let update = makeU16(device, M * H, seedBase &+ 0x1111, scale: scale)
            let logits = makeU16(device, 6, seedBase &+ 0x2222, scale: logitScale)
            let writeLogit = logits.contents().assumingMemoryBound(to: UInt16.self)
            let retentionLogit = writeLogit.advanced(by: 3)
            let readLogit = makeU16(device, 3, seedBase &+ 0x3333, scale: logitScale)
            let norm = makeU16(device, H, seedBase &+ 0x4444, scale: scale)

            // GPU write
            let cbW = queue.makeCommandBuffer()!
            do {
                let e = cbW.makeComputeCommandEncoder()!
                var tok = UInt32(M)
                var maxForget: Float = 0.1
                e.setComputePipelineState(exec.wideWriteInPlacePSO)
                e.setBuffer(streams, offset: 0, index: 0)
                e.setBuffer(update, offset: 0, index: 1)
                e.setBuffer(logits, offset: 0, index: 2)
                e.setBuffer(logits, offset: 3 * 2, index: 3)
                e.setBytes(&tok, length: 4, index: 4)
                e.setBytes(&maxForget, length: 4, index: 5)
                e.dispatchThreadgroups(MTLSize(width: (M * H + 127) / 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                e.endEncoding()
            }
            cbW.commit(); cbW.waitUntilCompleted()

            // GPU read
            let gpuOut = device.makeBuffer(length: M * H * 2, options: .storageModeShared)!
            let cbR = queue.makeCommandBuffer()!
            do {
                let e = cbR.makeComputeCommandEncoder()!
                var tok = UInt32(M)
                var eps: Float = 1e-5
                e.setComputePipelineState(exec.wideReadPSO)
                e.setBuffer(streams, offset: 0, index: 0)
                e.setBuffer(readLogit, offset: 0, index: 1)
                e.setBuffer(norm, offset: 0, index: 2)
                e.setBuffer(gpuOut, offset: 0, index: 3)
                e.setBytes(&tok, length: 4, index: 4)
                e.setBytes(&eps, length: 4, index: 5)
                e.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                e.endEncoding()
            }
            cbR.commit(); cbR.waitUntilCompleted()

            // Clone initial streams for CPU
            let cpuInit = makeU16(device, M * 3 * H, seedBase, scale: scale)
            let cpuStreams = device.makeBuffer(bytes: cpuInit.contents(), length: M * 3 * H * 2, options: .storageModeShared)!
            let cpuOut = device.makeBuffer(length: M * H * 2, options: .storageModeShared)!
            ttddCPUWideWriteInplaceBF16(
                cpuStreams.contents().assumingMemoryBound(to: UInt16.self),
                update.contents().assumingMemoryBound(to: UInt16.self),
                writeLogit, retentionLogit, Int32(M), 0.1
            )
            ttddCPUWideReadNormBF16(
                cpuStreams.contents().assumingMemoryBound(to: UInt16.self),
                readLogit.contents().assumingMemoryBound(to: UInt16.self),
                norm.contents().assumingMemoryBound(to: UInt16.self),
                cpuOut.contents().assumingMemoryBound(to: UInt16.self),
                Int32(M), 1e-5
            )
            let gs = streams.contents().assumingMemoryBound(to: UInt16.self)
            let cs = cpuStreams.contents().assumingMemoryBound(to: UInt16.self)
            var streamMismatch = 0
            for i in 0..<(M * 3 * H) where gs[i] != cs[i] { streamMismatch += 1; if streamMismatch == 1 { print("first stream mismatch M=\(M) i=\(i) gpu=\(gs[i]) cpu=\(cs[i])") } }
            let go = gpuOut.contents().assumingMemoryBound(to: UInt16.self)
            let co = cpuOut.contents().assumingMemoryBound(to: UInt16.self)
            var outMismatch = 0
            for i in 0..<(M * H) where go[i] != co[i] { outMismatch += 1; if outMismatch == 1 { print("first out mismatch M=\(M) i=\(i) gpu=\(go[i]) cpu=\(co[i])") } }
            if streamMismatch != 0 || outMismatch != 0 {
                print("V3-CPU-WIDE case=\(caseIdx) M=\(M) scale=\(scale) stream_mismatch=\(streamMismatch) out_mismatch=\(outMismatch)")
                let dbgBuf = device.makeBuffer(length: M * 2 * 4, options: .storageModeShared)!
                let cbd = queue.makeCommandBuffer()!
                let ed = cbd.makeComputeCommandEncoder()!
                var mt = UInt32(M)
                ed.setComputePipelineState(dbgPSO)
                ed.setBuffer(cpuStreams, offset: 0, index: 0)
                ed.setBuffer(readLogit, offset: 0, index: 1)
                ed.setBuffer(cpuOut, offset: 0, index: 2)
                ed.setBuffer(dbgBuf, offset: 0, index: 3)
                ed.setBytes(&mt, length: 4, index: 4)
                ed.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                ed.endEncoding(); cbd.commit(); cbd.waitUntilCompleted()
                let dp = dbgBuf.contents().assumingMemoryBound(to: Float.self)
                for m in 0..<M {
                    let gsum = dp[2*m], ginv = dp[2*m+1]
                    // CPU lane sums for token m
                    var fs: [Float] = []
                    let rp = readLogit.contents().assumingMemoryBound(to: UInt16.self)
                    for sidx in 0..<3 {
                        let logit = Float(bitPattern: UInt32(rp[sidx]) << 16)
                        let raw = Float(1.0 / (1.0 + expf(-logit)))
                        let br = bf16(raw)
                        fs.append(Float(bitPattern: UInt32(br) << 16))
                    }
                    let sb = cpuStreams.contents().assumingMemoryBound(to: UInt16.self)
                    var laneSum = [Float](repeating: 0, count: 32)
                    for l in 0..<32 {
                        var sum: Float = 0
                        for col in stride(from: l, to: 3072, by: 32) {
                            var mix: Float = 0
                            for sidx in 0..<3 {
                                let val = Float(bitPattern: UInt32(sb[m*3*3072 + sidx*3072 + col]) << 16)
                                mix = fmaf(fs[sidx], val, mix)
                            }
                            let b = bf16(mix)
                            let r = Float(bitPattern: UInt32(b) << 16)
                            sum = fmaf(r, r, sum)
                        }
                        laneSum[l] = sum
                    }
                    for off in [16,8,4,2,1] {
                        for i in 0..<off { laneSum[i] = laneSum[i] + laneSum[i+off] }
                    }
                    let csum = laneSum[0]
                    let cinv = 1.0 / sqrtf(csum * (1.0/3072.0) + 1e-5)
                    print("DBG m=\(m) gpu_sum=\(gsum.bitPattern) cpu_sum=\(csum.bitPattern) gpu_inv=\(ginv.bitPattern) cpu_inv=\(cinv.bitPattern)")
                }
            }
            XCTAssertEqual(streamMismatch, 0)
            XCTAssertEqual(outMismatch, 0)
          }
        }
    }
}
