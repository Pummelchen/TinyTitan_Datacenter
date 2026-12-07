import Foundation
import Metal
import os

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
    public let specCommandQueue: MTLCommandQueue
    public let library: MTLLibrary
    public static let useTicketBufferSync =
        ProcessInfo.processInfo.environment["TTDD_TICKET_SYNC"] == "1"
    public static let useStatusSpin =
        ProcessInfo.processInfo.environment["TTDD_STATUS_SPIN"] == "1"
    public static let useQ8SRAM4Row =
        ProcessInfo.processInfo.environment["TTDD_Q8_4ROW"] == "1"
    public static let useQ8Reg4Row =
        ProcessInfo.processInfo.environment["TTDD_Q8_REG4"] == "1"
    public static let useGDNNoSRAM =
        ProcessInfo.processInfo.environment["TTDD_GDN_NOSRAM"] == "1"
    public static let useGDNVec4 =
        ProcessInfo.processInfo.environment["TTDD_GDN_VEC4"] == "1"
    public static let useFusedHCUpMix =
        ProcessInfo.processInfo.environment["TTDD_FUSE_HC_UP_MIX"] == "1"
    public static let useFusedGDNConvPrep =
        ProcessInfo.processInfo.environment["TTDD_FUSE_GDN_CONV_PREP"] != "0"
    public static let useFusedHCSiLU =
        ProcessInfo.processInfo.environment["TTDD_FUSE_HC_SILU"] != "0"
    public static let useFusedSharedAdd =
        ProcessInfo.processInfo.environment["TTDD_FUSE_SHARED_ADD"] != "0"
    public static let useFusedInjectNorm =
        ProcessInfo.processInfo.environment["TTDD_FUSE_INJECT_NORM"] != "0"
    public static let useQ8SmallM =
        ProcessInfo.processInfo.environment["TTDD_Q8_SMALLM"] != "0"
    public static let useQ8K320SRAM =
        ProcessInfo.processInfo.environment["TTDD_Q8_K320"] != "0"
    public static let useQ8K10240Reg4 =
        ProcessInfo.processInfo.environment["TTDD_Q8_K10240_REG4"] == "1"
    public static let q8SXHMinRows: Int = {
        let mode = ProcessInfo.processInfo.environment["TTDD_Q8_SXH"] ?? "0"
        switch mode {
        case "0", "off", "false": return Int.max
        case "all", "1": return 2048
        case "512": return 512
        case "384": return 384
        case "lmhead": return 8192
        default: return Int(mode) ?? Int.max
        }
    }()
    public static let useMoE2Row =
        ProcessInfo.processInfo.environment["TTDD_MOE_2ROW"] != "0"
    public static let useMoE4RowSXH =
        ProcessInfo.processInfo.environment["TTDD_MOE_4ROW_SXH"] == "1"
    public static let useMoEDownSRAM =
        ProcessInfo.processInfo.environment["TTDD_MOE_DOWN_SRAM"] == "1"
    public static let useSeparateSpecQueue =
        ProcessInfo.processInfo.environment["TTDD_SPEC_QUEUE"] == "1"
    public static let useConcurrentEncoders =
        ProcessInfo.processInfo.environment["TTDD_CONCURRENT_ENC"] != "0"
    public let ioSharedEvent: MTLSharedEvent
    public let gpuCompletionEvent: MTLSharedEvent
    public let specCompletionEvent: MTLSharedEvent
    public let routerReadyEvent: MTLSharedEvent
    public let gpuTicketBuffer: MTLBuffer
    private var completionCounter: UInt64 = 0
    private var asyncTicketCounter: UInt64 = 0
    private var routerCounter: UInt64 = 0
    private var fenceLock = os_unfair_lock()

    public let gemvQ8InlinePSO: MTLComputePipelineState
    public let gemvQ8InlineSmallMPSO: MTLComputePipelineState
    public let gemvQ8InlineK320SRAMPSO: MTLComputePipelineState
    public let gemvQ8InlineSXH4RowPSO: MTLComputePipelineState
    public let gemvQ8Inline4RowPSO: MTLComputePipelineState
    public let gemvQ8InlineReg4PSO: MTLComputePipelineState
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
    public let moeFusedGateUpSwiGLU2RowPSO: MTLComputePipelineState
    public let moeFusedGateUpSwiGLU4RowSXHPSO: MTLComputePipelineState
    public let moeFusedDownAccumPSO: MTLComputePipelineState
    public let moeFusedDownAccumSRAMPSO: MTLComputePipelineState
    public let moePerSlotDownQ4PSO: MTLComputePipelineState
    public let moePerSlotDownQ4SRAMPSO: MTLComputePipelineState
    public let moeCanonicalReduceSharedPSO: MTLComputePipelineState
    public let addInplaceF32PSO: MTLComputePipelineState
    public let moeFusedGateUpSwiGLUQ2PSO: MTLComputePipelineState
    public let moeFusedDownAccumQ2PSO: MTLComputePipelineState
    public let moeFusedGateUpSwiGLUQ3PSO: MTLComputePipelineState
    public let moeFusedDownAccumQ3PSO: MTLComputePipelineState
    public let gdnGatedNormPSO: MTLComputePipelineState
    public let hcGroupedRMSNormPSO: MTLComputePipelineState
    public let hcWriteInjectAndRMSNormPSO: MTLComputePipelineState
    public let hcWriteInjectPSO: MTLComputePipelineState
    public let gdnConvDecodePSO: MTLComputePipelineState
    public let gdnDeltaDecodePSO: MTLComputePipelineState
    public let gdnDeltaDecodeNoSRAMPSO: MTLComputePipelineState
    public let gdnDeltaDecodeVec4PSO: MTLComputePipelineState
    public let gdnConvAndPrepDecodePSO: MTLComputePipelineState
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
    public let sharedScaleAddInplaceF32PSO: MTLComputePipelineState
    public let gdnPrepQKDecayBetaPSO: MTLComputePipelineState
    public let gemvBF16PSO: MTLComputePipelineState
    public let gemvQ4InlinePSO: MTLComputePipelineState
    public let roundFP16InplacePSO: MTLComputePipelineState
    public let writeU64TicketPSO: MTLComputePipelineState
    public let hcUpAndReadMixQ8K64PSO: MTLComputePipelineState
    public let pleExactDecodeFP16PSO: MTLComputePipelineState
    public let moeFusedGateUpSwiGLU2RowPlanarPSO: MTLComputePipelineState
    public let moeFusedDownAccumPlanarPSO: MTLComputePipelineState
    public let moePerSlotDownQ4PlanarPSO: MTLComputePipelineState
    public let prefillQ4GateUpPlanarPSO: MTLComputePipelineState
    public let prefillQ4DownPlanarPSO: MTLComputePipelineState
    public let prefillQ4DownByExpertPlanarPSO: MTLComputePipelineState

    public init() throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw MetalBackendError.noMetalDevice
        }
        guard let queue = dev.makeCommandQueue(),
              let specQueue = dev.makeCommandQueue(),
              let sharedEv = dev.makeSharedEvent(),
              let completionEv = dev.makeSharedEvent(),
              let specEv = dev.makeSharedEvent(),
              let routerEv = dev.makeSharedEvent(),
              let ticketBuf = dev.makeBuffer(length: 64, options: .storageModeShared)
        else {
            throw MetalBackendError.commandQueueCreationFailed
        }
        memset(ticketBuf.contents(), 0, 64)
        let lib: MTLLibrary
        do {
            lib = try dev.makeLibrary(source: MetalShaders.source, options: nil)
        } catch {
            throw MetalBackendError.libraryCompilationFailed(String(describing: error))
        }
        self.device = dev
        self.commandQueue = queue
        self.specCommandQueue = specQueue
        self.library = lib
        self.ioSharedEvent = sharedEv
        self.gpuCompletionEvent = completionEv
        self.specCompletionEvent = specEv
        self.routerReadyEvent = routerEv
        self.gpuTicketBuffer = ticketBuf
        self.gemvQ8InlinePSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline")
        self.gemvQ8InlineSmallMPSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline_smallm")
        self.gemvQ8InlineK320SRAMPSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_k320_sram")
        self.gemvQ8InlineSXH4RowPSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_sxh_4row")
        self.gemvQ8Inline4RowPSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline_4row")
        self.gemvQ8InlineReg4PSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline_reg4")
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
        self.moeFusedGateUpSwiGLU2RowPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_gate_up_swiglu_q4_2row")
        self.moeFusedGateUpSwiGLU4RowSXHPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_gate_up_swiglu_q4_4row_sxh")
        self.moeFusedDownAccumPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_down_accum_q4")
        self.moeFusedDownAccumSRAMPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_down_accum_q4_sram")
        self.moePerSlotDownQ4PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_per_slot_down_q4")
        self.moePerSlotDownQ4SRAMPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_per_slot_down_q4_sram")
        self.moeCanonicalReduceSharedPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_canonical_reduce_shared")
        self.addInplaceF32PSO = try Self.makePSO(dev: dev, lib: lib, name: "add_inplace_f32")
        self.moeFusedGateUpSwiGLUQ2PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_gate_up_swiglu_q2")
        self.moeFusedDownAccumQ2PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_down_accum_q2")
        self.moeFusedGateUpSwiGLUQ3PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_gate_up_swiglu_q3")
        self.moeFusedDownAccumQ3PSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_down_accum_q3")
        self.gdnGatedNormPSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_gated_norm")
        self.hcGroupedRMSNormPSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_grouped_rms_norm")
        self.hcWriteInjectAndRMSNormPSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_write_inject_and_rms_norm")
        self.hcWriteInjectPSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_write_inject")
        self.gdnConvDecodePSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_conv_decode")
        self.gdnDeltaDecodePSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_delta_decode")
        self.gdnDeltaDecodeNoSRAMPSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_delta_decode_nosram")
        self.gdnDeltaDecodeVec4PSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_delta_decode_vec4")
        self.gdnConvAndPrepDecodePSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_conv_and_prep_decode")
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
        self.sharedScaleAddInplaceF32PSO = try Self.makePSO(dev: dev, lib: lib, name: "shared_scale_add_inplace_f32")
        self.gdnPrepQKDecayBetaPSO = try Self.makePSO(dev: dev, lib: lib, name: "gdn_prep_qk_decay_beta")
        self.gemvBF16PSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_bf16")
        self.gemvQ4InlinePSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q4_g64_inline")
        self.roundFP16InplacePSO = try Self.makePSO(dev: dev, lib: lib, name: "round_fp16_inplace")
        self.writeU64TicketPSO = try Self.makePSO(dev: dev, lib: lib, name: "write_u64_ticket")
        self.hcUpAndReadMixQ8K64PSO = try Self.makePSO(dev: dev, lib: lib, name: "hc_up_and_read_mix_q8")
        self.pleExactDecodeFP16PSO = try Self.makePSO(dev: dev, lib: lib, name: "ple_exact_decode_fp16")
        self.moeFusedGateUpSwiGLU2RowPlanarPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_gate_up_swiglu_q4_2row_planar")
        self.moeFusedDownAccumPlanarPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_fused10_down_accum_q4_planar")
        self.moePerSlotDownQ4PlanarPSO = try Self.makePSO(dev: dev, lib: lib, name: "moe_per_slot_down_q4_planar")
        self.prefillQ4GateUpPlanarPSO = try Self.makePSO(dev: dev, lib: lib, name: "prefill_q4_gate_up_swiglu_planar")
        self.prefillQ4DownPlanarPSO = try Self.makePSO(dev: dev, lib: lib, name: "prefill_q4_down_accum_planar")
        self.prefillQ4DownByExpertPlanarPSO = try Self.makePSO(dev: dev, lib: lib, name: "prefill_q4_down_by_expert_planar")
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

    @inline(__always)
    public func nextRouterTicket() -> UInt64 {
        routerCounter &+= 1
        return routerCounter
    }

    @inline(__always)
    private func memoryAcquireFence() {
        os_unfair_lock_lock(&fenceLock)
        os_unfair_lock_unlock(&fenceLock)
    }

    @inline(__always)
    public func waitRouterTicket(
        _ ticket: UInt64,
        fallbackCommandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64 = 8_000_000
    ) {
        if routerReadyEvent.signaledValue >= ticket {
            memoryAcquireFence()
            return
        }
        let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
        var iter = 0
        while routerReadyEvent.signaledValue < ticket {
            iter &+= 1
            if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                fallbackCommandBuffer.waitUntilCompleted()
                return
            }
        }
        memoryAcquireFence()
    }

    @inline(__always)
    private func readTicketWordAcquire(offset: Int) -> UInt32 {
        os_unfair_lock_lock(&fenceLock)
        let word = gpuTicketBuffer.contents().load(fromByteOffset: offset, as: UInt32.self)
        os_unfair_lock_unlock(&fenceLock)
        return word
    }

    @inline(__always)
    private func encodeTicketWrite(
        into commandBuffer: MTLCommandBuffer,
        offset: Int,
        ticket: UInt64
    ) -> Bool {
        guard let tEnc = commandBuffer.makeComputeCommandEncoder() else { return false }
        var val = ticket
        tEnc.setComputePipelineState(writeU64TicketPSO)
        tEnc.setBuffer(gpuTicketBuffer, offset: offset, index: 0)
        tEnc.setBytes(&val, length: 8, index: 1)
        tEnc.dispatchThreads(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
        )
        tEnc.endEncoding()
        return true
    }

    @inline(__always)
    public func commitAsyncWithTicket(_ commandBuffer: MTLCommandBuffer) -> UInt64 {
        if Self.useStatusSpin {
            commandBuffer.commit()
            return 1
        }
        asyncTicketCounter &+= 1
        let ticket = asyncTicketCounter
        commandBuffer.encodeSignalEvent(specCompletionEvent, value: ticket)
        commandBuffer.commit()
        return ticket
    }

    @inline(__always)
    public func waitCompletionTicket(
        _ ticket: UInt64,
        fallbackCommandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64 = 8_000_000
    ) {
        if Self.useStatusSpin {
            if fallbackCommandBuffer.status.rawValue >= MTLCommandBufferStatus.completed.rawValue {
                memoryAcquireFence()
                return
            }
            let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
            var iter = 0
            while fallbackCommandBuffer.status.rawValue < MTLCommandBufferStatus.completed.rawValue {
                iter &+= 1
                if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                    fallbackCommandBuffer.waitUntilCompleted()
                    return
                }
            }
            memoryAcquireFence()
            return
        }
        if specCompletionEvent.signaledValue >= ticket {
            memoryAcquireFence()
            return
        }
        let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
        var iter = 0
        while specCompletionEvent.signaledValue < ticket {
            iter &+= 1
            if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                fallbackCommandBuffer.waitUntilCompleted()
                return
            }
        }
        memoryAcquireFence()
    }

    /// Commits `commandBuffer` and spin-waits with an ARM64 acquire fence.
    @inline(__always)
    public func commitAndSpinWait(
        _ commandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64 = 8_000_000
    ) -> Bool {
        if Self.useStatusSpin {
            commandBuffer.commit()
            if commandBuffer.status.rawValue >= MTLCommandBufferStatus.completed.rawValue {
                memoryAcquireFence()
                return commandBuffer.status == .completed
            }
            let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
            var iter = 0
            while commandBuffer.status.rawValue < MTLCommandBufferStatus.completed.rawValue {
                iter &+= 1
                if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                    commandBuffer.waitUntilCompleted()
                    return false
                }
            }
            memoryAcquireFence()
            return commandBuffer.status == .completed
        }
        completionCounter &+= 1
        let ticket = completionCounter
        commandBuffer.encodeSignalEvent(gpuCompletionEvent, value: ticket)
        commandBuffer.commit()
        if gpuCompletionEvent.signaledValue >= ticket {
            memoryAcquireFence()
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
        memoryAcquireFence()
        return true
    }

    /// Commits `commandBuffer`, runs `whileWaiting` on the CPU while the GPU executes, and spin-waits.
    @inline(__always)
    public func commitAndSpinWait(
        _ commandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64 = 8_000_000,
        whileWaiting: () throws -> Void
    ) rethrows -> Bool {
        if Self.useStatusSpin {
            commandBuffer.commit()
            try whileWaiting()
            if commandBuffer.status.rawValue >= MTLCommandBufferStatus.completed.rawValue {
                memoryAcquireFence()
                return commandBuffer.status == .completed
            }
            let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
            var iter = 0
            while commandBuffer.status.rawValue < MTLCommandBufferStatus.completed.rawValue {
                iter &+= 1
                if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                    commandBuffer.waitUntilCompleted()
                    return false
                }
            }
            memoryAcquireFence()
            return commandBuffer.status == .completed
        }
        completionCounter &+= 1
        let ticket = completionCounter
        commandBuffer.encodeSignalEvent(gpuCompletionEvent, value: ticket)
        commandBuffer.commit()
        try whileWaiting()
        if gpuCompletionEvent.signaledValue >= ticket {
            memoryAcquireFence()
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
        memoryAcquireFence()
        return true
    }
}
