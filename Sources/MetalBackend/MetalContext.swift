import Foundation
import Metal

public enum MetalBackendError: Error, Sendable {
    case noMetalDevice
    case commandQueueCreationFailed
    case libraryCompilationFailed(String)
    case functionNotFound(String)
    case bufferAllocationFailed(Int)
    case encoderCreationFailed
    case invalidShape(String)
}

/// Shared Metal execution context for Plan V3 kernels (M2-1).
public final class MetalContext: @unchecked Sendable {
    public let device: MTLDevice
    public let commandQueue: MTLCommandQueue
    public let library: MTLLibrary
    public let ioSharedEvent: MTLSharedEvent
    public let gpuCompletionEvent: MTLSharedEvent
    private var completionCounter: UInt64 = 0

    public let gemvQ8InlinePSO: MTLComputePipelineState
    public let gemmQ8InlinePSO: MTLComputePipelineState
    public let gemmQ8InlineB16PSO: MTLComputePipelineState
    public let addRoundFP16PSO: MTLComputePipelineState
    public let argmaxRowsPSO: MTLComputePipelineState
    public let argmaxRowsPairPSO: MTLComputePipelineState
    public let prefillQ4GateUpPSO: MTLComputePipelineState
    public let prefillQ4DownPSO: MTLComputePipelineState
    public let prefillQ4DownByExpertPSO: MTLComputePipelineState
    public let prefillQ4DownReducePSO: MTLComputePipelineState
    public let moeFusedGateUpSwiGLUPSO: MTLComputePipelineState
    public let moeFusedDownAccumPSO: MTLComputePipelineState
    public let moePerSlotDownQ4PSO: MTLComputePipelineState
    public let moeCanonicalReduceSharedPSO: MTLComputePipelineState
    public let addInplaceF32PSO: MTLComputePipelineState
    public let moeFusedGateUpSwiGLUQ2PSO: MTLComputePipelineState
    public let moeFusedDownAccumQ2PSO: MTLComputePipelineState
    public let moeFusedGateUpSwiGLUQ3PSO: MTLComputePipelineState
    public let moeFusedDownAccumQ3PSO: MTLComputePipelineState
    public let gdnGatedNormPSO: MTLComputePipelineState
    public let hcGroupedRMSNormPSO: MTLComputePipelineState
    public let hcWriteInjectPSO: MTLComputePipelineState
    public let gdnConvDecodePSO: MTLComputePipelineState
    public let gdnDeltaDecodePSO: MTLComputePipelineState
    public let qsaNormRoPEAndKV8WritePSO: MTLComputePipelineState
    public let qsaIndexerPoolScorePSO: MTLComputePipelineState
    public let qsaIndexerPooledScorePSO: MTLComputePipelineState
    public let qsaIndexerSelectPSO: MTLComputePipelineState
    public let qsaSparseAttentionDecodePSO: MTLComputePipelineState
    public let pleFP16ToFloatPSO: MTLComputePipelineState
    public let pleGateValuePSO: MTLComputePipelineState
    public let pleConvResidualPSO: MTLComputePipelineState
    public let hcSiLUScaleFP16PSO: MTLComputePipelineState
    public let hcReadMixFP16PSO: MTLComputePipelineState
    public let hcWriteInjectLogitsPSO: MTLComputePipelineState
    public let sharedSwiGLUFP16PSO: MTLComputePipelineState
    public let sharedScalarScalePSO: MTLComputePipelineState
    public let gdnPrepQKDecayBetaPSO: MTLComputePipelineState
    public let gemvBF16PSO: MTLComputePipelineState
    public let gemvQ4InlinePSO: MTLComputePipelineState
    public let roundFP16InplacePSO: MTLComputePipelineState

    public init() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw MetalBackendError.noMetalDevice
        }
        guard let queue = dev.makeCommandQueue(),
              let sharedEv = dev.makeSharedEvent(),
              let completionEv = dev.makeSharedEvent()
        else {
            throw MetalBackendError.commandQueueCreationFailed
        }
        let lib: MTLLibrary
        do {
            lib = try dev.makeLibrary(source: MetalShaders.source, options: nil)
        } catch {
            throw MetalBackendError.libraryCompilationFailed(String(describing: error))
        }
        self.device = dev
        self.commandQueue = queue
        self.library = lib
        self.ioSharedEvent = sharedEv
        self.gpuCompletionEvent = completionEv
        self.gemvQ8InlinePSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline")
        self.gemmQ8InlinePSO = try Self.makePSO(dev: dev, lib: lib, name: "gemm_q8_g64_inline")
        self.gemmQ8InlineB16PSO = try Self.makePSO(dev: dev, lib: lib, name: "gemm_q8_g64_inline_b8")
        self.addRoundFP16PSO = try Self.makePSO(dev: dev, lib: lib, name: "add_round_fp16")
        self.argmaxRowsPSO = try Self.makePSO(dev: dev, lib: lib, name: "argmax_rows")
        self.argmaxRowsPairPSO = try Self.makePSO(dev: dev, lib: lib, name: "argmax_rows_pair")
        self.prefillQ4GateUpPSO = try Self.makePSO(dev: dev, lib: lib, name: "prefill_q4_gate_up_swiglu")
        self.prefillQ4DownPSO = try Self.makePSO(dev: dev, lib: lib, name: "prefill_q4_down_accum")
        self.prefillQ4DownByExpertPSO = try Self.makePSO(dev: dev, lib: lib, name: "prefill_q4_down_by_expert")
        self.prefillQ4DownReducePSO = try Self.makePSO(dev: dev, lib: lib, name: "prefill_q4_down_reduce")
        self.moeFusedGateUpSwiGLUPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_gate_up_swiglu_q4")
        self.moeFusedDownAccumPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_down_accum_q4")
        self.moePerSlotDownQ4PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_per_slot_down_q4")
        self.moeCanonicalReduceSharedPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_canonical_reduce_shared")
        self.addInplaceF32PSO = try Self.makePSO(dev: dev, lib: lib, name: "add_inplace_f32")
        self.moeFusedGateUpSwiGLUQ2PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_gate_up_swiglu_q2")
        self.moeFusedDownAccumQ2PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_down_accum_q2")
        self.moeFusedGateUpSwiGLUQ3PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_gate_up_swiglu_q3")
        self.moeFusedDownAccumQ3PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_down_accum_q3")
        self.gdnGatedNormPSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_gated_norm")
        self.hcGroupedRMSNormPSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_grouped_rms_norm")
        self.hcWriteInjectPSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_write_inject")
        self.gdnConvDecodePSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_conv_decode")
        self.gdnDeltaDecodePSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_delta_decode")
        self.qsaNormRoPEAndKV8WritePSO = try Self.makePSO(dev: dev, lib: lib, name: "qsa_norm_rope_and_kv8_write")
        self.qsaIndexerPoolScorePSO = try Self.makePSO(dev: dev, lib: lib, name: "qsa_indexer_pool_score")
        self.qsaIndexerPooledScorePSO = try Self.makePSO(dev: dev, lib: lib, name: "qsa_indexer_pooled_score")
        self.qsaIndexerSelectPSO = try Self.makePSO(dev: dev, lib: lib, name: "qsa_select_decode")
        self.qsaSparseAttentionDecodePSO = try Self.makePSO(dev: dev, lib: lib, name: "qsa_sparse_attention_decode")
        self.pleFP16ToFloatPSO = try Self.makePSO(dev: dev, lib: lib, name: "ple_fp16_to_float")
        self.pleGateValuePSO = try Self.makePSO(dev: dev, lib: lib, name: "ple_gate_value")
        self.pleConvResidualPSO = try Self.makePSO(dev: dev, lib: lib, name: "ple_conv_residual")
        self.hcSiLUScaleFP16PSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_silu_scale_fp16")
        self.hcReadMixFP16PSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_read_mix_fp16")
        self.hcWriteInjectLogitsPSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_write_inject_logits")
        self.sharedSwiGLUFP16PSO = try Self.makePSO(dev: dev, lib: lib, name: "shared_swiglu_fp16")
        self.sharedScalarScalePSO = try Self.makePSO(dev: dev, lib: lib, name: "shared_scalar_scale")
        self.gdnPrepQKDecayBetaPSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_prep_qk_decay_beta")
        self.gemvBF16PSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_bf16")
        self.gemvQ4InlinePSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q4_g64_inline")
        self.roundFP16InplacePSO = try Self.makePSO(dev: dev, lib: lib, name: "round_fp16_inplace")
    }

    private static func makePSO(dev: MTLDevice, lib: MTLLibrary, name: String) throws -> MTLComputePipelineState {
        guard let fn = lib.makeFunction(name: name) else {
            throw MetalBackendError.functionNotFound(name)
        }
        return try dev.makeComputePipelineState(function: fn)
    }

    public func makeSharedBuffer(byteCount: Int) throws -> MTLBuffer {
        let aligned = max(16, (byteCount + 15) & ~15)
        guard let buf = device.makeBuffer(length: aligned, options: .storageModeShared) else {
            throw MetalBackendError.bufferAllocationFailed(aligned)
        }
        return buf
    }

    /// Commits `commandBuffer` with an `MTLSharedEvent` hardware signal and spin-waits in user space
    /// on `gpuCompletionEvent.signaledValue`, bypassing XNU/IOKit `MTLCommandBuffer.waitUntilCompleted()`
    /// thread sleep/wake latency (~140 us/CB). Returns `true` if satisfied via `MTLSharedEvent`, or
    /// `false` after falling back to `commandBuffer.waitUntilCompleted()`.
    @inline(__always)
    public func commitAndSpinWait(
        _ commandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64 = 8_000_000
    ) -> Bool {
        completionCounter &+= 1
        let ticket = completionCounter
        commandBuffer.encodeSignalEvent(gpuCompletionEvent, value: ticket)
        commandBuffer.commit()
        if gpuCompletionEvent.signaledValue >= ticket {
            return true
        }
        let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
        var iter = 0
        while gpuCompletionEvent.signaledValue < ticket {
            iter &+= 1
            if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                commandBuffer.waitUntilCompleted()
                return false
            }
        }
        return true
    }
}
