import Core
import Foundation
import Metal
import Synchronization
import os

public enum GPUSyncMode: String, Sendable, Equatable {
    case sharedEvent = "sharedEvent"
    case ticketBuffer = "ticketBuffer"
    case statusSpin = "statusSpin"

    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> GPUSyncMode {
        if env["TTDD_STATUS_SPIN"] == "1" { return .statusSpin }
        if env["TTDD_TICKET_SYNC"] == "1" { return .ticketBuffer }
        return .sharedEvent
    }
}

public struct GPUSyncTelemetry: Sendable, Equatable {
    public let mode: GPUSyncMode
    public let ticketBufferWaits: UInt64
    public let sharedEventWaits: UInt64
    public let statusSpinWaits: UInt64
    public let timeoutFallbacks: UInt64

    public init(
        mode: GPUSyncMode,
        ticketBufferWaits: UInt64,
        sharedEventWaits: UInt64,
        statusSpinWaits: UInt64,
        timeoutFallbacks: UInt64
    ) {
        self.mode = mode
        self.ticketBufferWaits = ticketBufferWaits
        self.sharedEventWaits = sharedEventWaits
        self.statusSpinWaits = statusSpinWaits
        self.timeoutFallbacks = timeoutFallbacks
    }
}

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
    public let syncMode: GPUSyncMode
    public static var useTicketBufferSync: Bool {
        GPUSyncMode.fromEnvironment() == .ticketBuffer
    }
    public static var useStatusSpin: Bool {
        GPUSyncMode.fromEnvironment() == .statusSpin
    }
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
    public static let ticketSlotStride = 128
    public static let ticketSlotCount = 4

    public let ioSharedEvent: MTLSharedEvent
    public let gpuCompletionEvent: MTLSharedEvent
    public let asyncMainCompletionEvent: MTLSharedEvent
    public let specCompletionEvent: MTLSharedEvent
    public let routerReadyEvent: MTLSharedEvent
    public let gpuTicketBuffer: MTLBuffer
    private let ticketNotifyQueue: DispatchQueue
    private let ticketEventListener: MTLSharedEventListener
    private var completionCounter: UInt64 = 0
    private var asyncMainEventCounter: UInt64 = 0
    private var asyncSpecEventCounter: UInt64 = 0
    private var routerCounter: UInt64 = 0
    private var ticketSignalCounters: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)
    private var slotTicketCounters: (UInt32, UInt32, UInt32, UInt32) = (0, 0, 0, 0)
    private let ticketBufferWaitCount = Atomic<UInt64>(0)
    private let sharedEventWaitCount = Atomic<UInt64>(0)
    private let statusSpinWaitCount = Atomic<UInt64>(0)
    private let timeoutFallbackCount = Atomic<UInt64>(0)
    private var fenceLock = os_unfair_lock()

    public let gemvQ8InlinePSO: MTLComputePipelineState
    public let gemvQ8InlineSmallMPSO: MTLComputePipelineState
    public let gemvQ8InlineK320SRAMPSO: MTLComputePipelineState
    public let gemvQ8InlineSXH4RowPSO: MTLComputePipelineState
    public let gemvQ8Inline4RowPSO: MTLComputePipelineState
    public let gemvQ8InlineReg4PSO: MTLComputePipelineState
    public let gemmQ8InlinePSO: MTLComputePipelineState
    public let gemmQ8InlineB16PSO: MTLComputePipelineState
    public let gemmBF16PSO: MTLComputePipelineState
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
    public let qsaIKCopyFP16PSO: MTLComputePipelineState
    public let writeU64TicketPSO: MTLComputePipelineState
    public let hcUpAndReadMixQ8K64PSO: MTLComputePipelineState
    public let pleExactDecodeFP16PSO: MTLComputePipelineState
    public let moeFusedGateUpSwiGLU2RowPlanarPSO: MTLComputePipelineState
    public let moeFusedDownAccumPlanarPSO: MTLComputePipelineState
    public let moePerSlotDownQ4PlanarPSO: MTLComputePipelineState
    public let prefillQ4GateUpPlanarPSO: MTLComputePipelineState
    public let prefillQ4DownPlanarPSO: MTLComputePipelineState
    public let prefillQ4DownByExpertPlanarPSO: MTLComputePipelineState

    public init(syncMode: GPUSyncMode = .fromEnvironment()) throws {
        guard let dev = MTLCreateSystemDefaultDevice() else {
            throw MetalBackendError.noMetalDevice
        }
        let ticketBufBytes = Self.ticketSlotCount * Self.ticketSlotStride
        guard let queue = dev.makeCommandQueue(),
              let specQueue = dev.makeCommandQueue(),
              let sharedEv = dev.makeSharedEvent(),
              let completionEv = dev.makeSharedEvent(),
              let asyncMainEv = dev.makeSharedEvent(),
              let specEv = dev.makeSharedEvent(),
              let routerEv = dev.makeSharedEvent(),
              let ticketBuf = dev.makeBuffer(length: ticketBufBytes, options: .storageModeShared)
        else {
            throw MetalBackendError.commandQueueCreationFailed
        }
        memset(ticketBuf.contents(), 0, ticketBufBytes)
        for slot in 0..<Self.ticketSlotCount {
            ticketBuf.contents()
                .advanced(by: slot * Self.ticketSlotStride)
                .assumingMemoryBound(to: Atomic<UInt32>.self)
                .initialize(to: Atomic<UInt32>(0))
        }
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
        self.syncMode = syncMode
        self.ioSharedEvent = sharedEv
        self.gpuCompletionEvent = completionEv
        self.asyncMainCompletionEvent = asyncMainEv
        self.specCompletionEvent = specEv
        self.routerReadyEvent = routerEv
        self.gpuTicketBuffer = ticketBuf
        let notifyQ = DispatchQueue(label: "ttdd.metal.ticket.notify", qos: .userInteractive)
        self.ticketNotifyQueue = notifyQ
        self.ticketEventListener = MTLSharedEventListener(dispatchQueue: notifyQ)
        self.gemvQ8InlinePSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline")
        self.gemvQ8InlineSmallMPSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline_smallm")
        self.gemvQ8InlineK320SRAMPSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_k320_sram")
        self.gemvQ8InlineSXH4RowPSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_sxh_4row")
        self.gemvQ8Inline4RowPSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline_4row")
        self.gemvQ8InlineReg4PSO = try Self.makePSO(dev: dev, lib: lib, name: "gemv_q8_g64_inline_reg4")
        self.gemmQ8InlinePSO = try Self.makePSO(dev: dev, lib: lib, name: "gemm_q8_g64_inline")
        self.gemmQ8InlineB16PSO = try Self.makePSO(dev: dev, lib: lib, name: "gemm_q8_g64_inline_b8")
        self.gemmBF16PSO = try Self.makePSO(dev: dev, lib: lib, name: "gemm_bf16")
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
        self.qsaIKCopyFP16PSO = try Self.makePSO(dev: dev, lib: lib, name: "qsa_ik_copy_fp16")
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

    public var syncTelemetry: GPUSyncTelemetry {
        GPUSyncTelemetry(
            mode: syncMode,
            ticketBufferWaits: ticketBufferWaitCount.load(ordering: .relaxed),
            sharedEventWaits: sharedEventWaitCount.load(ordering: .relaxed),
            statusSpinWaits: statusSpinWaitCount.load(ordering: .relaxed),
            timeoutFallbacks: timeoutFallbackCount.load(ordering: .relaxed)
        )
    }

    public func resetSyncTelemetry() {
        ticketBufferWaitCount.store(0, ordering: .relaxed)
        sharedEventWaitCount.store(0, ordering: .relaxed)
        statusSpinWaitCount.store(0, ordering: .relaxed)
        timeoutFallbackCount.store(0, ordering: .relaxed)
    }

    @inline(__always)
    public func ticketSlotWord(slot: Int) -> UInt32 {
        precondition(slot >= 0 && slot < Self.ticketSlotCount)
        return gpuTicketBuffer.contents()
            .advanced(by: slot * Self.ticketSlotStride)
            .assumingMemoryBound(to: Atomic<UInt32>.self)
            .pointee
            .load(ordering: .acquiring)
    }

    internal func seedTicketSlotForTesting(slot: Int, value: UInt32) {
        precondition(slot >= 0 && slot < Self.ticketSlotCount)
        switch slot {
        case 0: slotTicketCounters.0 = value
        case 1: slotTicketCounters.1 = value
        case 2: slotTicketCounters.2 = value
        default: slotTicketCounters.3 = value
        }
        gpuTicketBuffer.contents()
            .advanced(by: slot * Self.ticketSlotStride)
            .assumingMemoryBound(to: Atomic<UInt32>.self)
            .pointee
            .store(value, ordering: .releasing)
    }

    @inline(__always)
    private func nextSlotTicket(slot: Int) -> UInt32 {
        switch slot {
        case 0:
            slotTicketCounters.0 &+= 1
            return slotTicketCounters.0
        case 1:
            slotTicketCounters.1 &+= 1
            return slotTicketCounters.1
        case 2:
            slotTicketCounters.2 &+= 1
            return slotTicketCounters.2
        default:
            slotTicketCounters.3 &+= 1
            return slotTicketCounters.3
        }
    }

    @inline(__always)
    private static func isTicketReached(observed: UInt32, target: UInt32) -> Bool {
        Int32(bitPattern: observed &- target) >= 0
    }

    @inline(__always)
    private func memoryAcquireFence() {
        os_unfair_lock_lock(&fenceLock)
        os_unfair_lock_unlock(&fenceLock)
    }

    @inline(__always)
    private func readTicketSlotAcquire(slot: Int) -> UInt32 {
        gpuTicketBuffer.contents()
            .advanced(by: slot * Self.ticketSlotStride)
            .assumingMemoryBound(to: Atomic<UInt32>.self)
            .pointee
            .load(ordering: .acquiring)
    }

    @inline(__always)
    private func readTicketSlotSeqCst(slot: Int) -> UInt32 {
        gpuTicketBuffer.contents()
            .advanced(by: slot * Self.ticketSlotStride)
            .assumingMemoryBound(to: Atomic<UInt32>.self)
            .pointee
            .load(ordering: .sequentiallyConsistent)
    }

    @inline(__always)
    private func nextTicketEventValue(slot: Int) -> UInt64 {
        switch slot {
        case 0:
            ticketSignalCounters.0 &+= 1
            return ticketSignalCounters.0
        case 1:
            ticketSignalCounters.1 &+= 1
            return ticketSignalCounters.1
        case 2:
            ticketSignalCounters.2 &+= 1
            return ticketSignalCounters.2
        default:
            ticketSignalCounters.3 &+= 1
            return ticketSignalCounters.3
        }
    }

    @inline(__always)
    private func ticketBackingEvent(slot: Int) -> MTLSharedEvent {
        switch slot {
        case 0: gpuCompletionEvent
        case 1: routerReadyEvent
        case 2: asyncMainCompletionEvent
        default: specCompletionEvent
        }
    }

    /// Encodes a cache-coherent GPU-to-CPU ticket publication into `gpuTicketBuffer[slot]`.
    /// On Apple Silicon unified memory, shader `atomic_store_explicit` + `atomic_thread_fence(thread_scope_device)`
    /// orders within `thread_scope_device` (GPU cores) only and does NOT flush prior multi-core GPU shader caches
    /// to system/CPU memory before a single-thread shader store reaches `gpuTicketBuffer`. By pairing
    /// `encodeSignalEvent` (which forces the AGX firmware cache flush) with `MTLSharedEventListener` releasing
    /// `ticket` into `gpuTicketBuffer[slot]`, CPU threads spinning via ARMv8.3 `ldapr` (`load(ordering: .acquiring)`)
    /// poll pure user-space RAM with zero `signaledValue` IOKit/ObjC accessors in the spin loop while guaranteeing
    /// 100% cross-core GPU-to-CPU memory visibility (including mid-command-buffer router signals).
    @inline(__always)
    private func encodeTicketWrite(
        into commandBuffer: MTLCommandBuffer,
        slot: Int,
        ticket: UInt32
    ) -> Bool {
        let ev = ticketBackingEvent(slot: slot)
        let evVal = nextTicketEventValue(slot: slot)
        let slotRaw = UnsafeMutableRawPointer(
            gpuTicketBuffer.contents().advanced(by: slot * Self.ticketSlotStride)
        )
        let rawAddr = Int(bitPattern: slotRaw)
        ev.notify(ticketEventListener, atValue: evVal) { _, _ in
            guard let ptr = UnsafeMutableRawPointer(bitPattern: rawAddr) else { return }
            ptr.assumingMemoryBound(to: Atomic<UInt32>.self)
                .pointee
                .store(ticket, ordering: .releasing)
        }
        commandBuffer.encodeSignalEvent(ev, value: evVal)
        return true
    }

    @inline(__always)
    private func spinWaitOnTicketSlot(
        slot: Int,
        target: UInt32,
        fallbackCommandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64
    ) -> Bool {
        ticketBufferWaitCount.wrappingAdd(1, ordering: .relaxed)
        if Self.isTicketReached(observed: readTicketSlotAcquire(slot: slot), target: target) {
            _ = readTicketSlotSeqCst(slot: slot)
            return true
        }
        if spinNanoseconds == 0 {
            timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
            fallbackCommandBuffer.waitUntilCompleted()
            return false
        }
        let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
        var iter = 0
        while !Self.isTicketReached(observed: readTicketSlotAcquire(slot: slot), target: target) {
            iter &+= 1
            if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                fallbackCommandBuffer.waitUntilCompleted()
                return false
            }
        }
        _ = readTicketSlotSeqCst(slot: slot)
        return true
    }

    @inline(__always)
    public func nextRouterTicket() -> UInt64 {
        routerCounter &+= 1
        return routerCounter
    }

    /// Encodes a mid-command-buffer router readiness signal right after the router encoder ends
    /// and before the shared-expert encoder starts in the same command buffer.
    @inline(__always)
    public func encodeRouterReadySignal(into commandBuffer: MTLCommandBuffer) -> UInt64 {
        if syncMode == .ticketBuffer {
            let t32 = nextSlotTicket(slot: 1)
            if encodeTicketWrite(into: commandBuffer, slot: 1, ticket: t32) {
                return (UInt64(1) << 32) | UInt64(t32)
            }
        }
        let rTicket = nextRouterTicket()
        commandBuffer.encodeSignalEvent(routerReadyEvent, value: rTicket)
        return rTicket
    }

    /// When causal profiling (`TTDD_CAUSAL_PROFILE=1`) is enabled, attaches a non-blocking completion handler
    /// recording the hardware AGX `gpuStartTime` / `gpuEndTime` in the same Mach-timebase nanosecond domain
    /// as `CausalProfiler.nowNanoseconds()`, and returns the assigned monotonic `cbID`.
    @inline(__always)
    public func attachCausalGPUExecutionProbe(
        _ commandBuffer: MTLCommandBuffer,
        hwOp: CausalEventOp,
        layer: UInt8? = nil,
        auxID: UInt32 = 0
    ) -> UInt32 {
        let cp = CausalProfiler.shared
        guard cp.enabled else { return 0 }
        let tok = cp.currentDecodeToken
        guard tok != 0xFFFF_FFFF else { return 0 }
        let ly = layer ?? cp.currentLayer
        let cbID = cp.nextCommandBufferID()
        commandBuffer.addCompletedHandler { finishedCB in
            let gs = CausalProfiler.machSecondsToNanoseconds(finishedCB.gpuStartTime)
            let ge = CausalProfiler.machSecondsToNanoseconds(finishedCB.gpuEndTime)
            if gs > 0 && ge >= gs {
                cp.record(
                    op: hwOp, flags: CausalEventFlags.start,
                    layer: ly, tokenPos: tok, auxID: auxID, cbID: cbID, timestampNs: gs
                )
                cp.record(
                    op: hwOp, flags: CausalEventFlags.end,
                    layer: ly, tokenPos: tok, auxID: auxID, cbID: cbID, timestampNs: ge
                )
            }
        }
        return cbID
    }

    @inline(__always)
    public func waitRouterTicket(
        _ ticket: UInt64,
        fallbackCommandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64 = 8_000_000
    ) {
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        if prof {
            cp.record(op: .cpuSyncWait, flags: CausalEventFlags.start, auxID: 1)
        }
        defer {
            if prof {
                cp.record(op: .cpuSyncWait, flags: CausalEventFlags.end, auxID: 1)
            }
        }
        if syncMode == .ticketBuffer && (ticket >> 32) == 1 {
            let target32 = UInt32(truncatingIfNeeded: ticket)
            _ = spinWaitOnTicketSlot(
                slot: 1,
                target: target32,
                fallbackCommandBuffer: fallbackCommandBuffer,
                spinNanoseconds: spinNanoseconds
            )
            return
        }
        sharedEventWaitCount.wrappingAdd(1, ordering: .relaxed)
        if routerReadyEvent.signaledValue >= ticket {
            memoryAcquireFence()
            return
        }
        if spinNanoseconds == 0 {
            timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
            fallbackCommandBuffer.waitUntilCompleted()
            return
        }
        let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
        var iter = 0
        while routerReadyEvent.signaledValue < ticket {
            iter &+= 1
            if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                fallbackCommandBuffer.waitUntilCompleted()
                return
            }
        }
        memoryAcquireFence()
    }

    @inline(__always)
    public func commitAsyncWithTicket(
        _ commandBuffer: MTLCommandBuffer,
        onSeparateSpecQueue: Bool = false
    ) -> UInt64 {
        switch syncMode {
        case .statusSpin:
            commandBuffer.commit()
            return 1
        case .ticketBuffer:
            let slot = onSeparateSpecQueue ? 3 : 2
            let t32 = nextSlotTicket(slot: slot)
            if encodeTicketWrite(into: commandBuffer, slot: slot, ticket: t32) {
                commandBuffer.commit()
                return (UInt64(slot) << 32) | UInt64(t32)
            }
            fallthrough
        case .sharedEvent:
            if onSeparateSpecQueue {
                asyncSpecEventCounter &+= 1
                let ticket = asyncSpecEventCounter
                commandBuffer.encodeSignalEvent(specCompletionEvent, value: ticket)
                commandBuffer.commit()
                return (UInt64(0xFE) << 56) | (ticket & 0x00FF_FFFF_FFFF_FFFF)
            } else {
                asyncMainEventCounter &+= 1
                let ticket = asyncMainEventCounter
                commandBuffer.encodeSignalEvent(asyncMainCompletionEvent, value: ticket)
                commandBuffer.commit()
                return (UInt64(0xFD) << 56) | (ticket & 0x00FF_FFFF_FFFF_FFFF)
            }
        }
    }

    @inline(__always)
    public func waitCompletionTicket(
        _ ticket: UInt64,
        fallbackCommandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64 = 8_000_000
    ) {
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        if prof {
            cp.record(op: .cpuSyncWait, flags: CausalEventFlags.start, auxID: 2)
        }
        defer {
            if prof {
                cp.record(op: .cpuSyncWait, flags: CausalEventFlags.end, auxID: 2)
            }
        }
        if syncMode == .statusSpin {
            statusSpinWaitCount.wrappingAdd(1, ordering: .relaxed)
            if fallbackCommandBuffer.status.rawValue >= MTLCommandBufferStatus.completed.rawValue {
                memoryAcquireFence()
                return
            }
            if spinNanoseconds == 0 {
                timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                fallbackCommandBuffer.waitUntilCompleted()
                return
            }
            let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
            var iter = 0
            while fallbackCommandBuffer.status.rawValue < MTLCommandBufferStatus.completed.rawValue {
                iter &+= 1
                if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                    timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                    fallbackCommandBuffer.waitUntilCompleted()
                    return
                }
            }
            memoryAcquireFence()
            return
        }
        let tag = ticket >> 56
        if syncMode == .ticketBuffer && tag == 0 {
            let slot = Int((ticket >> 32) & 0xFF)
            if slot == 2 || slot == 3 {
                let target32 = UInt32(truncatingIfNeeded: ticket)
                _ = spinWaitOnTicketSlot(
                    slot: slot,
                    target: target32,
                    fallbackCommandBuffer: fallbackCommandBuffer,
                    spinNanoseconds: spinNanoseconds
                )
                return
            }
        }
        sharedEventWaitCount.wrappingAdd(1, ordering: .relaxed)
        let ev: MTLSharedEvent = (tag == 0xFD) ? asyncMainCompletionEvent : specCompletionEvent
        let rawTicket = (tag == 0xFD || tag == 0xFE) ? (ticket & 0x00FF_FFFF_FFFF_FFFF) : ticket
        if ev.signaledValue >= rawTicket {
            memoryAcquireFence()
            return
        }
        if spinNanoseconds == 0 {
            timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
            fallbackCommandBuffer.waitUntilCompleted()
            return
        }
        let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
        var iter = 0
        while ev.signaledValue < rawTicket {
            iter &+= 1
            if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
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
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        defer {
            if prof {
                cp.record(op: .cpuSyncWait, flags: CausalEventFlags.end, auxID: 0)
            }
        }
        switch syncMode {
        case .statusSpin:
            statusSpinWaitCount.wrappingAdd(1, ordering: .relaxed)
            if prof { cp.record(op: .cpuGPUSubmit, flags: CausalEventFlags.instant) }
            commandBuffer.commit()
            if prof { cp.record(op: .cpuSyncWait, flags: CausalEventFlags.start, auxID: 0) }
            if commandBuffer.status.rawValue >= MTLCommandBufferStatus.completed.rawValue {
                memoryAcquireFence()
                return commandBuffer.status == .completed
            }
            if spinNanoseconds == 0 {
                timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                commandBuffer.waitUntilCompleted()
                return false
            }
            let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
            var iter = 0
            while commandBuffer.status.rawValue < MTLCommandBufferStatus.completed.rawValue {
                iter &+= 1
                if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                    timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                    commandBuffer.waitUntilCompleted()
                    return false
                }
            }
            memoryAcquireFence()
            return commandBuffer.status == .completed

        case .ticketBuffer:
            let t32 = nextSlotTicket(slot: 0)
            if encodeTicketWrite(into: commandBuffer, slot: 0, ticket: t32) {
                if prof { cp.record(op: .cpuGPUSubmit, flags: CausalEventFlags.instant) }
                commandBuffer.commit()
                if prof { cp.record(op: .cpuSyncWait, flags: CausalEventFlags.start, auxID: 0) }
                return spinWaitOnTicketSlot(
                    slot: 0,
                    target: t32,
                    fallbackCommandBuffer: commandBuffer,
                    spinNanoseconds: spinNanoseconds
                )
            }
            fallthrough

        case .sharedEvent:
            sharedEventWaitCount.wrappingAdd(1, ordering: .relaxed)
            completionCounter &+= 1
            let ticket = completionCounter
            commandBuffer.encodeSignalEvent(gpuCompletionEvent, value: ticket)
            if prof { cp.record(op: .cpuGPUSubmit, flags: CausalEventFlags.instant) }
            commandBuffer.commit()
            if prof { cp.record(op: .cpuSyncWait, flags: CausalEventFlags.start, auxID: 0) }
            if gpuCompletionEvent.signaledValue >= ticket {
                memoryAcquireFence()
                return true
            }
            if spinNanoseconds == 0 {
                timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                commandBuffer.waitUntilCompleted()
                return false
            }
            let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
            var iter = 0
            while gpuCompletionEvent.signaledValue < ticket {
                iter &+= 1
                if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                    timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                    commandBuffer.waitUntilCompleted()
                    return false
                }
            }
            memoryAcquireFence()
            return true
        }
    }

    /// Commits `commandBuffer`, runs `whileWaiting` on the CPU while the GPU executes, and spin-waits.
    @inline(__always)
    public func commitAndSpinWait(
        _ commandBuffer: MTLCommandBuffer,
        spinNanoseconds: UInt64 = 8_000_000,
        whileWaiting: () throws -> Void
    ) rethrows -> Bool {
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        var waitStarted = false
        defer {
            if prof && waitStarted {
                cp.record(op: .cpuSyncWait, flags: CausalEventFlags.end, auxID: 0)
            }
        }
        switch syncMode {
        case .statusSpin:
            statusSpinWaitCount.wrappingAdd(1, ordering: .relaxed)
            if prof { cp.record(op: .cpuGPUSubmit, flags: CausalEventFlags.instant) }
            commandBuffer.commit()
            try whileWaiting()
            if prof {
                waitStarted = true
                cp.record(op: .cpuSyncWait, flags: CausalEventFlags.start, auxID: 0)
            }
            if commandBuffer.status.rawValue >= MTLCommandBufferStatus.completed.rawValue {
                memoryAcquireFence()
                return commandBuffer.status == .completed
            }
            if spinNanoseconds == 0 {
                timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                commandBuffer.waitUntilCompleted()
                return false
            }
            let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
            var iter = 0
            while commandBuffer.status.rawValue < MTLCommandBufferStatus.completed.rawValue {
                iter &+= 1
                if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                    timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                    commandBuffer.waitUntilCompleted()
                    return false
                }
            }
            memoryAcquireFence()
            return commandBuffer.status == .completed

        case .ticketBuffer:
            let t32 = nextSlotTicket(slot: 0)
            if encodeTicketWrite(into: commandBuffer, slot: 0, ticket: t32) {
                if prof { cp.record(op: .cpuGPUSubmit, flags: CausalEventFlags.instant) }
                commandBuffer.commit()
                try whileWaiting()
                if prof {
                    waitStarted = true
                    cp.record(op: .cpuSyncWait, flags: CausalEventFlags.start, auxID: 0)
                }
                return spinWaitOnTicketSlot(
                    slot: 0,
                    target: t32,
                    fallbackCommandBuffer: commandBuffer,
                    spinNanoseconds: spinNanoseconds
                )
            }
            fallthrough

        case .sharedEvent:
            sharedEventWaitCount.wrappingAdd(1, ordering: .relaxed)
            completionCounter &+= 1
            let ticket = completionCounter
            commandBuffer.encodeSignalEvent(gpuCompletionEvent, value: ticket)
            if prof { cp.record(op: .cpuGPUSubmit, flags: CausalEventFlags.instant) }
            commandBuffer.commit()
            try whileWaiting()
            if prof {
                waitStarted = true
                cp.record(op: .cpuSyncWait, flags: CausalEventFlags.start, auxID: 0)
            }
            if gpuCompletionEvent.signaledValue >= ticket {
                memoryAcquireFence()
                return true
            }
            if spinNanoseconds == 0 {
                timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                commandBuffer.waitUntilCompleted()
                return false
            }
            let deadline = DispatchTime.now().uptimeNanoseconds &+ spinNanoseconds
            var iter = 0
            while gpuCompletionEvent.signaledValue < ticket {
                iter &+= 1
                if (iter & 31) == 0 && DispatchTime.now().uptimeNanoseconds >= deadline {
                    timeoutFallbackCount.wrappingAdd(1, ordering: .relaxed)
                    commandBuffer.waitUntilCompleted()
                    return false
                }
            }
            memoryAcquireFence()
            return true
        }
    }
}
