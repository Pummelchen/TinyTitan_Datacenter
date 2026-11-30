import Foundation
import Metal
import Darwin
import MetalBackend

/// Per-rank decode session state for Plan V3 (M4-1).
/// Keeps total resident state well inside the 8 GB M2 zero-swap budget (~230 MiB at 32K).
public final class SessionState: @unchecked Sendable {
    public struct Config: Sendable {
        public let hiddenDim: Int
        public let hcStreams: Int
        public let gdnLayers: Int
        public let qsaLayers: Int
        public let gdnLocalHeads: Int
        public let gdnKeyDim: Int
        public let gdnValueDim: Int
        public let gdnLocalConvChannels: Int
        public let qsaLocalQHeads: Int
        public let qsaLocalKVHeads: Int
        public let qsaHeadDim: Int
        public let maxSeqLen: Int
        public let topKExperts: Int
        public let maxSliceChannels: Int

        public init(
            hiddenDim: Int = 2560,
            hcStreams: Int = 4,
            gdnLayers: Int = 36,
            qsaLayers: Int = 12,
            gdnLocalHeads: Int = 12,
            gdnKeyDim: Int = 128,
            gdnValueDim: Int = 128,
            gdnLocalConvChannels: Int = 2048,
            qsaLocalQHeads: Int = 8,
            qsaLocalKVHeads: Int = 1,
            qsaHeadDim: Int = 256,
            maxSeqLen: Int = 32768,
            topKExperts: Int = 10,
            maxSliceChannels: Int = 192
        ) {
            self.hiddenDim = hiddenDim
            self.hcStreams = hcStreams
            self.gdnLayers = gdnLayers
            self.qsaLayers = qsaLayers
            self.gdnLocalHeads = gdnLocalHeads
            self.gdnKeyDim = gdnKeyDim
            self.gdnValueDim = gdnValueDim
            self.gdnLocalConvChannels = gdnLocalConvChannels
            self.qsaLocalQHeads = qsaLocalQHeads
            self.qsaLocalKVHeads = qsaLocalKVHeads
            self.qsaHeadDim = qsaHeadDim
            self.maxSeqLen = maxSeqLen
            self.topKExperts = topKExperts
            self.maxSliceChannels = maxSliceChannels
        }
    }

    public let config: Config
    public let wideResidual: MTLBuffer
    public let normedWide: MTLBuffer
    public let blockIn: MTLBuffer
    public let blockOut: MTLBuffer
    public let moeHidden: MTLBuffer
    public let moePartialOut: MTLBuffer
    public let moeDescriptors: MTLBuffer

    public let gdnRecurrentStates: [MTLBuffer]
    public let gdnConvStates: [MTLBuffer]
    public let qsaKCache: [MTLBuffer]
    public let qsaKScales: [MTLBuffer]
    public let qsaVCache: [MTLBuffer]
    public let qsaVScales: [MTLBuffer]

    public var currentPosition: Int = 0

    public init(context: MetalContext, config: Config = Config()) throws {
        self.config = config
        let wideBytes = config.hcStreams * config.hiddenDim * 4
        self.wideResidual = try context.makeSharedBuffer(byteCount: wideBytes)
        self.normedWide = try context.makeSharedBuffer(byteCount: wideBytes)
        self.blockIn = try context.makeSharedBuffer(byteCount: config.hiddenDim * 4)
        self.blockOut = try context.makeSharedBuffer(byteCount: config.hiddenDim * 4)
        self.moeHidden = try context.makeSharedBuffer(byteCount: config.topKExperts * config.maxSliceChannels * 4)
        self.moePartialOut = try context.makeSharedBuffer(byteCount: config.hiddenDim * 4)
        self.moeDescriptors = try context.makeSharedBuffer(
            byteCount: config.topKExperts * MemoryLayout<FusedSliceDescriptor>.stride
        )

        let gdnStateBytes = config.gdnLocalHeads * config.gdnKeyDim * config.gdnValueDim * 4
        let gdnConvBytes = config.gdnLocalConvChannels * 3 * 4
        self.gdnRecurrentStates = try (0..<config.gdnLayers).map { _ in
            try context.makeSharedBuffer(byteCount: gdnStateBytes)
        }
        self.gdnConvStates = try (0..<config.gdnLayers).map { _ in
            try context.makeSharedBuffer(byteCount: gdnConvBytes)
        }

        let kvBytes = config.maxSeqLen * config.qsaLocalKVHeads * config.qsaHeadDim
        let scaleBytes = config.maxSeqLen * config.qsaLocalKVHeads * 2
        self.qsaKCache = try (0..<config.qsaLayers).map { _ in try context.makeSharedBuffer(byteCount: kvBytes) }
        self.qsaKScales = try (0..<config.qsaLayers).map { _ in try context.makeSharedBuffer(byteCount: scaleBytes) }
        self.qsaVCache = try (0..<config.qsaLayers).map { _ in try context.makeSharedBuffer(byteCount: kvBytes) }
        self.qsaVScales = try (0..<config.qsaLayers).map { _ in try context.makeSharedBuffer(byteCount: scaleBytes) }
    }

    /// Returns the process's current physical memory footprint in bytes (macOS `phys_footprint`).
    public static func currentPhysicalFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
            }
        }
        return kr == KERN_SUCCESS ? info.phys_footprint : 0
    }

    /// Returns system-wide swap used in bytes (`vm.swapusage.xsu_used`).
    public static func currentSwapUsedBytes() -> UInt64 {
        var swap = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        let rc = sysctlbyname("vm.swapusage", &swap, &size, nil, 0)
        return rc == 0 ? swap.xsu_used : 0
    }
}
