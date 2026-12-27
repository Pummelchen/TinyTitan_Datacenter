import Foundation
import Metal
import Darwin
import MetalBackend

public enum SessionStateError: Error, Equatable, Sendable {
    case sequenceCapacityExceeded(required: Int, maximum: Int)
}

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
    public private(set) var qsaKCache: [MTLBuffer]
    public private(set) var qsaKScales: [MTLBuffer]
    public private(set) var qsaVCache: [MTLBuffer]
    public private(set) var qsaVScales: [MTLBuffer]
    public private(set) var allocatedSeqLen: Int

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

        let initialSeq = min(config.maxSeqLen, 1024)
        self.allocatedSeqLen = initialSeq
        let kvBytes = initialSeq * config.qsaLocalKVHeads * config.qsaHeadDim
        self.qsaKCache = try (0..<config.qsaLayers).map { _ in try context.makeSharedBuffer(byteCount: kvBytes) }
        self.qsaKScales = []
        self.qsaVCache = try (0..<config.qsaLayers).map { _ in try context.makeSharedBuffer(byteCount: kvBytes) }
        self.qsaVScales = []
    }

    /// Dynamically grows KV8 buffers on demand up to `config.maxSeqLen` (e.g. 256K),
    /// keeping physical memory minimal (~6 MiB) for short/medium prompts.
    /// Single-thread confinement contract: must be called exclusively from the owning rank decode/prefill thread.
    public func ensureSeqCapacity(_ requiredPositions: Int, context: MetalContext) throws {
        guard requiredPositions <= config.maxSeqLen else {
            throw SessionStateError.sequenceCapacityExceeded(
                required: requiredPositions, maximum: config.maxSeqLen)
        }
        guard requiredPositions > allocatedSeqLen else { return }
        var newLen = max(allocatedSeqLen, 1024)
        while newLen < requiredPositions && newLen < config.maxSeqLen {
            newLen = min(config.maxSeqLen, newLen * 2)
        }
        newLen = min(config.maxSeqLen, max(newLen, requiredPositions))
        let newKVBytes = newLen * config.qsaLocalKVHeads * config.qsaHeadDim
        var retired: [MTLBuffer] = []
        retired.reserveCapacity(qsaKCache.count + qsaVCache.count)
        func grow(_ arr: inout [MTLBuffer], newBytes: Int) throws {
            for i in 0..<arr.count {
                let old = arr[i]
                let fresh = try context.makeSharedBuffer(byteCount: newBytes, allowHeap: false)
                let copyBytes = min(old.length, newBytes)
                memcpy(fresh.contents(), old.contents(), copyBytes)
                if newBytes > copyBytes {
                    memset(fresh.contents().advanced(by: copyBytes), 0, newBytes - copyBytes)
                }
                arr[i] = fresh
                retired.append(old)
            }
        }
        try grow(&qsaKCache, newBytes: newKVBytes)
        try grow(&qsaVCache, newBytes: newKVBytes)
        context.removeFromResidencySet(retired)
        allocatedSeqLen = newLen
        context.commitResidencySet()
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

    /// Absolute high-water mark since process launch, including transient Metal allocations.
    public static func lifetimePhysicalFootprintPeakBytes() throws -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: info) / MemoryLayout<natural_t>.stride)
        let capacity = Int(count)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        let offset = MemoryLayout<task_vm_info_data_t>.offset(of: \.ledger_phys_footprint_peak)
        guard status == KERN_SUCCESS, let offset,
            Int(count) * MemoryLayout<natural_t>.stride >= offset + MemoryLayout<Int64>.size,
            info.ledger_phys_footprint_peak > 0
        else {
            throw DecodeMeasurementError.unavailableCounter("ledger_phys_footprint_peak")
        }
        return UInt64(info.ledger_phys_footprint_peak)
    }

    /// Host lifetime swap-out pages detect transient paging between the endpoint samples.
    public static func swapObservation() throws -> (usedBytes: UInt64, pagesOut: UInt64) {
        var swap = xsw_usage()
        var size = MemoryLayout.size(ofValue: swap)
        guard sysctlbyname("vm.swapusage", &swap, &size, nil, 0) == 0,
            size == MemoryLayout.size(ofValue: swap)
        else { throw DecodeMeasurementError.unavailableCounter("vm.swapusage") }

        var info = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: info) / MemoryLayout<integer_t>.stride)
        let host = mach_host_self()
        defer { _ = mach_port_deallocate(mach_task_self_, host) }
        let capacity = Int(count)
        let status = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: capacity) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        let offset = MemoryLayout<vm_statistics64_data_t>.offset(of: \.swapouts)
        guard status == KERN_SUCCESS, let offset,
            Int(count) * MemoryLayout<integer_t>.stride >= offset + MemoryLayout<UInt64>.size
        else { throw DecodeMeasurementError.unavailableCounter("vm.swapouts") }
        return (swap.xsu_used, info.swapouts)
    }

    /// Returns system-wide swap used in bytes (`vm.swapusage.xsu_used`).
    public static func currentSwapUsedBytes() -> UInt64 {
        var swap = xsw_usage()
        var size = MemoryLayout<xsw_usage>.size
        let rc = sysctlbyname("vm.swapusage", &swap, &size, nil, 0)
        return rc == 0 ? swap.xsu_used : 0
    }
}
